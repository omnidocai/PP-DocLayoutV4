//! pp-doclayoutv4: images or folders in, one JSON per image out (the Python package's format).
//!
//!     pp-doclayoutv4 page.png scans/ -o out [--model PP-DocLayoutV4.onnx] [--conf 0.5] [--threads 8] [--device cpu]

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use serde_json::json;

const IMAGE_EXT: [&str; 7] = ["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"];

const USAGE: &str = "usage: pp-doclayoutv4 [options] <images or folders>...
  -o, --out DIR      output folder (default v4_out)
  --model FILE       ONNX model (default PP-DocLayoutV4.onnx in the current folder, else beside this program)
  --conf X           score threshold (default 0.5)
  --threads N        CPU threads (default 0: ONNX Runtime's default)
  --device NAME      cpu (default); cuda, dml or openvino when built with that cargo feature";

fn ext_ok(p: &Path) -> bool {
    p.extension().and_then(|e| e.to_str()).map_or(false, |e| IMAGE_EXT.contains(&e.to_ascii_lowercase().as_str()))
}

fn collect(p: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if p.is_dir() {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(p)?.map(|e| e.map(|e| e.path())).collect::<Result<_, _>>()?;
        entries.sort();
        for e in entries {
            if e.is_dir() {
                collect(&e, out)?;
            } else if ext_ok(&e) {
                out.push(e);
            }
        }
    } else if ext_ok(p) {
        out.push(p.to_path_buf());
    } else {
        eprintln!("skip {}: not an image (PDF pages: use the Python package, or render them to PNG first)", p.display());
    }
    Ok(())
}

/// One output name per page: the file stem, with _2, _3 ... when an earlier page of the run already has it (same file
/// name in two folders, or page.png and page.jpg). Case is ignored, as Windows and macOS file systems do.
fn output_names(pages: &[PathBuf]) -> Vec<String> {
    let mut used = HashSet::new();
    let mut names = vec![];
    for p in pages {
        let base = p.file_stem().unwrap_or_default().to_string_lossy().into_owned();
        let (mut name, mut k) = (base.clone(), 2);
        while !used.insert(name.to_lowercase()) {
            name = format!("{base}_{k}");
            k += 1;
        }
        names.push(name);
    }
    names
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut out, mut model, mut conf, mut threads, mut device) =
        (PathBuf::from("v4_out"), None::<PathBuf>, 0.5f64, 0usize, "cpu".to_string());
    let mut inputs = vec![];
    while let Some(a) = args.next() {
        let mut val = || args.next().with_context(|| format!("{a} needs a value"));
        match a.as_str() {
            "-o" | "--out" => out = PathBuf::from(val()?),
            "--model" => model = Some(PathBuf::from(val()?)),
            "--conf" => conf = val()?.parse()?,
            "--threads" => threads = val()?.parse()?,
            "--device" => device = val()?,
            "-h" | "--help" => {
                println!("{USAGE}");
                return Ok(());
            }
            s if s.starts_with('-') => bail!("unknown option {s}\n{USAGE}"),
            _ => inputs.push(PathBuf::from(a)),
        }
    }
    if inputs.is_empty() {
        bail!("{USAGE}");
    }
    let model_path = model.unwrap_or_else(|| {
        let here = PathBuf::from("PP-DocLayoutV4.onnx");
        let beside = std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.join("PP-DocLayoutV4.onnx")));
        match beside {
            Some(b) if !here.exists() && b.exists() => b,
            _ => here,
        }
    });
    if !model_path.exists() {
        bail!("model not found: {} (download it with python download_model.py, see the README)", model_path.display());
    }
    let mut pages = vec![];
    for p in &inputs {
        collect(p, &mut pages)?;
    }
    if pages.is_empty() {
        bail!("no images found");
    }
    std::fs::create_dir_all(&out)?;
    let t_load = Instant::now();
    let mut m = pp_doclayoutv4::Model::new(&model_path, threads, &device)?;
    println!("{} page(s); model {}; device {device}; threads {}; model loaded in {:.1} s", pages.len(),
             model_path.display(), if threads == 0 { "default".to_string() } else { threads.to_string() },
             t_load.elapsed().as_secs_f64());
    let t0 = Instant::now();
    let mut failed = 0;
    for (p, name) in pages.iter().zip(output_names(&pages)) {
        let t = Instant::now();
        let page = match pp_doclayoutv4::load_page(p) {
            Ok(page) => page,
            Err(e) => {
                eprintln!("failed {}: {e:#}", p.display());
                failed += 1;
                continue;
            }
        };
        let dets = m.detect(&page, conf as f32)?;
        let det_json: Vec<_> = dets
            .iter()
            .map(|d| {
                json!({"read_index": d.read_index, "class": d.class, "class_name": d.class_name, "conf": d.conf as f64,
                       "box": d.bbox, "quad": d.quad})
            })
            .collect();
        let rec = json!({"source": p.to_string_lossy(), "page": null, "width": page.width, "height": page.height,
                         "conf_thres": conf, "device": device, "detections": det_json});
        std::fs::write(out.join(format!("{name}.json")), serde_json::to_string(&rec)?)?;
        println!("{name}: {} boxes, {:.2} s", dets.len(), t.elapsed().as_secs_f64());
    }
    let wall = t0.elapsed().as_secs_f64();
    let done = pages.len() - failed;
    println!("done: {done} page(s) in {wall:.1} s = {:.2} pages/s; JSON in {}", done as f64 / wall, out.display());
    if failed > 0 {
        bail!("{failed} page(s) failed, see above");
    }
    Ok(())
}
