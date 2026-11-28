//! PP-DocLayoutV4 document layout analysis on ONNX Runtime: 25 layout classes, a four-point box per region and the
//! reading order of the page, from the same ONNX model and with the same pre- and post-processing as the Python
//! package.
//!
//! ```no_run
//! let mut model = pp_doclayoutv4::Model::new("PP-DocLayoutV4.onnx".as_ref(), 0, "cpu")?;
//! let page = pp_doclayoutv4::load_page("page.png".as_ref())?;
//! for d in model.detect(&page, 0.5)? {
//!     println!("{} {} {:.3} {:?}", d.read_index, d.class_name, d.conf, d.bbox);
//! }
//! # Ok::<(), anyhow::Error>(())
//! ```

pub mod post;
pub mod resize;

use std::path::Path;

use anyhow::{bail, Context, Result};
use image::{DynamicImage, ImageDecoder, ImageReader};
use ort::session::builder::{GraphOptimizationLevel, SessionBuilder};
use ort::session::Session;
use ort::value::Tensor;

pub use resize::S;

pub const LABELS: [&str; 25] = [
    "abstract", "algorithm", "aside_text", "chart", "content", "display_formula", "doc_title", "figure_title",
    "footer", "footer_image", "footnote", "formula_number", "header", "header_image", "image", "inline_formula",
    "number", "paragraph_title", "reference", "reference_content", "seal", "table", "text", "vertical_text",
    "vision_footnote",
];

/// One region, in reading order.
#[derive(Debug, Clone)]
pub struct Detection {
    /// 1, 2, ... in reading order
    pub read_index: usize,
    pub class: i64,
    pub class_name: &'static str,
    pub conf: f32,
    /// axis-aligned rectangle in page pixels: x1, y1, x2, y2
    pub bbox: [i64; 4],
    /// the model's four-point box, one decimal
    pub quad: [[f64; 2]; 4],
}

/// A decoded page: RGB, row-major, 3 bytes a pixel.
pub struct Page {
    pub rgb: Vec<u8>,
    pub width: usize,
    pub height: usize,
}

/// Decodes an image file (PNG, JPEG, BMP, TIFF, WebP), applying its EXIF orientation as OpenCV's imread does.
pub fn load_page(path: &Path) -> Result<Page> {
    let mut decoder = ImageReader::open(path)?
        .with_guessed_format()?
        .into_decoder()
        .with_context(|| format!("cannot decode {}", path.display()))?;
    let orientation = decoder.orientation()?;
    let mut img = DynamicImage::from_decoder(decoder).with_context(|| format!("cannot decode {}", path.display()))?;
    img.apply_orientation(orientation);
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    Ok(Page { rgb: rgb.into_raw(), width: w as usize, height: h as usize })
}

/// The ONNX model in an ONNX Runtime session.
pub struct Model {
    session: Session,
    pub device: String,
}

impl Model {
    /// `device`: cpu, or cuda / dml / openvino when built with that cargo feature. `threads` 0: ONNX Runtime's default.
    pub fn new(path: &Path, threads: usize, device: &str) -> Result<Self> {
        let mut b = Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_inter_threads(1)?;
        if threads > 0 {
            b = b.with_intra_threads(threads)?;
        }
        b = with_device(b, device)?;
        let session = b
            .commit_from_file(path)
            .with_context(|| format!("cannot load the model {}", path.display()))?;
        Ok(Self { session, device: device.to_string() })
    }

    /// The network on one page.
    pub fn run(&mut self, page: &Page) -> Result<post::RawOutputs> {
        let x = resize::to_tensor(&resize::resize_rgb(&page.rgb, page.height, page.width));
        let s = S as f32;
        let image = Tensor::from_array(([1usize, 3, S, S], x))?;
        let im_shape = Tensor::from_array(([1usize, 2], vec![s, s]))?;
        let scale = vec![(S as f64 / page.height as f64) as f32, (S as f64 / page.width as f64) as f32];
        let scale_factor = Tensor::from_array(([1usize, 2], scale))?;
        let out = self
            .session
            .run(ort::inputs!["image" => image, "im_shape" => im_shape, "scale_factor" => scale_factor])?;
        if out.len() < 5 {
            bail!("the model has {} outputs, expected at least 5", out.len());
        }
        Ok(post::RawOutputs {
            det: out[0].try_extract_tensor::<f32>()?.1.to_vec(),
            num: out[1].try_extract_tensor::<i32>()?.1.to_vec(),
            qi: out[2].try_extract_tensor::<i64>()?.1.to_vec(),
            rel: out[3].try_extract_tensor::<f32>()?.1.to_vec(),
            roor: out[4].try_extract_tensor::<f32>()?.1.to_vec(),
        })
    }

    /// Regions of one page above the score threshold, in reading order.
    pub fn detect(&mut self, page: &Page, conf: f32) -> Result<Vec<Detection>> {
        let raw = self.run(page)?;
        Ok(post::postprocess(&raw, page.height, page.width, conf))
    }
}

fn with_device(b: SessionBuilder, device: &str) -> Result<SessionBuilder> {
    Ok(match device {
        "cpu" => b,
        #[cfg(feature = "cuda")]
        "cuda" => b.with_execution_providers([ort::execution_providers::CUDAExecutionProvider::default()
            .build()
            .error_on_failure()])?,
        #[cfg(feature = "directml")]
        "dml" => b.with_execution_providers([ort::execution_providers::DirectMLExecutionProvider::default()
            .build()
            .error_on_failure()])?,
        #[cfg(feature = "openvino")]
        "openvino" => b.with_execution_providers([ort::execution_providers::OpenVINOExecutionProvider::default()
            .build()
            .error_on_failure()])?,
        other => bail!("device {other:?} is not in this build: cpu, or build with --features cuda, directml or openvino"),
    })
}
