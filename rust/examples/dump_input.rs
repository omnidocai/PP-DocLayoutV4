//! Writes the network's 800 x 800 RGB input of an image as raw bytes (800 * 800 * 3), to compare the decode and resize
//! with OpenCV's.
//!
//!     cargo run --release --example dump_input -- page.png page.rgb

fn main() -> anyhow::Result<()> {
    let a: Vec<String> = std::env::args().collect();
    anyhow::ensure!(a.len() == 3, "usage: dump_input <image> <out.rgb>");
    let page = pp_doclayoutv4::load_page(a[1].as_ref())?;
    std::fs::write(&a[2], pp_doclayoutv4::resize::resize_rgb(&page.rgb, page.height, page.width))?;
    Ok(())
}
