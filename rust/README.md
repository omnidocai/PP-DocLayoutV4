# pp-doclayoutv4 (Rust)

PP-DocLayoutV4 document layout analysis in Rust on ONNX Runtime ([`ort`](https://crates.io/crates/ort)): 25 layout
classes, a four-point box per region and the reading order of the page. Same ONNX model, same pre- and post-processing
and the same JSON output as the Python package in the parent folder of
[github.com/omnidocai/PP-DocLayoutV4](https://github.com/omnidocai/PP-DocLayoutV4).

## Build and run

```bash
cargo build --release                    # downloads ONNX Runtime for your platform at build time
python ../download_model.py              # or: curl -LO https://huggingface.co/omnidoc/PP-DocLayoutV4/resolve/main/PP-DocLayoutV4.onnx
target/release/pp-doclayoutv4 page.png scans/ -o out --model PP-DocLayoutV4.onnx
```

| option | default | |
|---|---|---|
| `-o / --out` | `v4_out` | output folder, one `<name>.json` per image |
| `--model` | `PP-DocLayoutV4.onnx` (current folder, else beside the program) | ONNX model |
| `--conf` | 0.5 | score threshold |
| `--threads` | 0 (ONNX Runtime's default) | CPU threads |
| `--device` | `cpu` | `cuda`, `dml` or `openvino` when built with `--features cuda`, `directml` or `openvino` |

Inputs are image files (PNG, JPEG, BMP, TIFF, WebP) or folders; for PDF pages use the Python package or render them to
images first. An ONNX Runtime already on the machine can be used instead of the download:
`cargo build --release --no-default-features --features load-dynamic`, then run with
`ORT_DYLIB_PATH=/path/to/libonnxruntime.so`.

## As a library

```rust
let mut model = pp_doclayoutv4::Model::new("PP-DocLayoutV4.onnx".as_ref(), 0, "cpu")?;
let page = pp_doclayoutv4::load_page("page.png".as_ref())?;
for d in model.detect(&page, 0.5)? {
    println!("{} {} {:.3} {:?}", d.read_index, d.class_name, d.conf, d.bbox);
}
```

## How close to the Python package

The post-processing follows the Python code step by step in float32, including numpy's order of summation. The input
resize reproduces OpenCV's default cubic resize (`cv2.resize(INTER_CUBIC)`, which runs Intel IPP code on x86) up to
about 0.01% of the pixel values, which differ by one; JPEG files are decoded by the `image` crate rather than
libjpeg-turbo. The parity of the regions with official Paddle inference is reported in the main README.

## License

Apache-2.0. The reading-order decoding follows PaddleX (Apache-2.0). PP-DocLayoutV4 is a model by the PaddlePaddle
team; the model file is subject to its upstream terms.
