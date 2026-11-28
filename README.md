# PP-DocLayoutV4 ONNX

Document layout analysis with **PP-DocLayoutV4** on CPUs and GPUs from several makers, from one ONNX model and one
Python file: 25 layout classes, a four-point box per region and the reading order of the page.

**Paper**: [PP-DocLayoutV4 Everywhere: An ONNX Port with Box-Level Parity across CPUs and GPUs](paper/PP-DocLayoutV4-ONNX.pdf)
· **Website**: [omnidoc.top](https://omnidoc.top)

![Speed against PaddleX's official Python API: (a) V100, pages/s; (b) Xeon, s/page](docs/speed.svg)

One page at a time on one machine, against PaddleX's official Python API: **1.32x** on an NVIDIA V100 (14.4 against
10.9 pages/s), **1.42x** with ONNX Runtime and **1.36x** with OpenVINO on an Intel Xeon (4.61 and 4.80 against 6.53
s/page), with the regions of official Paddle inference (see *Results*).

| `--device` | hardware | runtime | install |
|---|---|---|---|
| `cpu` | any x86-64 CPU (Intel, AMD) | ONNX Runtime | `pip install -r requirements.txt -r requirements-cpu.txt` |
| `openvino`, `openvino:CPU` | Intel CPUs (AMD CPUs run it too) | OpenVINO | `... -r requirements-openvino.txt` |
| `openvino:GPU` | Intel integrated and Arc GPUs | OpenVINO | `... -r requirements-openvino.txt` |
| `openvino:NPU` | Intel Core Ultra NPUs | OpenVINO | `... -r requirements-openvino.txt` |
| `cuda` | NVIDIA GPUs | ONNX Runtime | `... -r requirements-cuda.txt` |
| `dml` | Windows 10/11, any DirectX 12 GPU: AMD Radeon, Intel, NVIDIA | ONNX Runtime DirectML | `... -r requirements-directml.txt` |
| `migraphx` | AMD Instinct / Radeon on Linux (ROCm) | AMD's ONNX Runtime build | see *AMD GPUs* |
| `rocm` | AMD GPUs on Linux, older ONNX Runtime ROCm builds | AMD's ONNX Runtime build | see *AMD GPUs* |

Everything runs in FP32 (OpenVINO is told so: its GPU plugin would otherwise use FP16), so every device returns the
official model's boxes; see *Results* and the paper in [`paper/`](paper/).

## Quick start

Put `PP-DocLayoutV4.onnx` next to `v4_layout.py` (the model file is distributed separately, see *Model file*), then:

```bash
bash run.sh page.png scans/ paper.pdf -o out --vis                                 # CPU
V4_RUNTIME=openvino bash run.sh scans/ -o out --device openvino                    # Intel CPU
V4_RUNTIME=openvino bash run.sh scans/ -o out --device openvino:GPU                # Intel GPU
V4_RUNTIME=cuda bash run.sh scans/ -o out --device cuda                            # NVIDIA GPU
```

Windows:

```bat
run.bat page.png scans\ paper.pdf -o out --vis
set V4_RUNTIME=directml
run.bat scans\ -o out --device dml
```

The first run creates `.venv-<runtime>` next to the script and installs `requirements.txt` (numpy, OpenCV, PyMuPDF)
plus `requirements-<runtime>.txt`; each runtime keeps its own environment. Set `PIP_INDEX_URL` to use a mirror.

### AMD GPUs (Linux)

ONNX Runtime's AMD builds are published by AMD with ROCm rather than on PyPI. Install ROCm and ONNX Runtime with the
MIGraphX execution provider as AMD's ROCm documentation describes, then `pip install -r requirements.txt` in the same
environment and run with `--device migraphx` (older builds: `--device rocm`). The script checks that the runtime has
the execution provider it needs and says which package to install if not. On Windows, AMD GPUs use `--device dml`.

## In your own code

```python
import v4_layout as v4

model = v4.V4Onnx("PP-DocLayoutV4.onnx", threads=0, device="openvino")   # load once
bgr = v4.load_page("page.png", None, 150)
h, w = bgr.shape[:2]
boxes = v4.postprocess(model.run(v4.preprocess(bgr)[None], [(h, w)]), 0, h, w, conf=0.5)
for b in boxes:
    print(b["read_index"], b["class_name"], b["conf"], b["box"])
```

`example.py` does the same from the command line: `python example.py page.png --device openvino`.

## Output

One JSON per image (`out/<name>.json`) or PDF page (`out/<name>_p0001.json`):

```json
{"source": "paper.pdf", "page": 1, "width": 1275, "height": 1650, "conf_thres": 0.5, "device": "cpu",
 "detections": [
   {"read_index": 1, "class": 17, "class_name": "paragraph_title", "conf": 0.93,
    "box": [150.0, 200.0, 600.0, 230.0], "quad": [[150.2, 199.8], [600.1, 200.0], [600.0, 230.1], [150.1, 230.0]]}
 ]}
```

Detections come in reading order; `box` is the axis-aligned rectangle in page pixels, `quad` the model's four-point
box. `--vis` also writes `<name>.vis.jpg` with the boxes, reading order numbers, classes and scores drawn.

| option | default | |
|---|---|---|
| `-o / --out` | `v4_out` | output folder |
| `--model` | `PP-DocLayoutV4.onnx` next to the script | model file |
| `--device` | `cpu` | see the table above |
| `--conf` | 0.5 | score threshold |
| `--threads` | 0 (the runtime's default) | CPU threads per worker (`cpu`, `openvino:CPU`) |
| `--workers` | 1 | pages in parallel, one model each |
| `--dpi` | 150 | PDF render resolution |
| `--vis` | off | draw the boxes |

## Pipeline

1. **Pre-processing**: decode, bicubic resize to 800 x 800, BGR to RGB, x / 255, NCHW float32; `im_shape` = 800,
   `scale_factor` = (800 / h, 800 / w).
2. **Network**: the official PP-DocLayoutV4 inference graph exported with paddle2onnx 2.1.0 (opset 17, FP32). Inputs
   `image` [N, 3, 800, 800], `im_shape` [N, 2], `scale_factor` [N, 2]; outputs: detection rows [M, 10] (class, score,
   four corners), rows per page [N], query indices [N, 300], relation and successor logits [N, 300, 300], [N, 5].
3. **Post-processing**: score threshold, reading order from the relation and successor logits (PaddleX's V4 decoding),
   rectangle NMS (0.6 within a class, 0.98 across classes), the official full-page image drop, sort by reading order,
   +0.5 px shift in the 800 x 800 frame, integer coordinates.

## Results

**Same regions as official Paddle.** 470 public pages (arXiv papers and DocLayNet pages), score threshold 0.5, the
post-processing above; reference: the official inference graph in Paddle Inference 3.3.1 on an NVIDIA V100, FP32.
Regions are matched one to one (same class, IoU >= 0.5).

| | ONNX Runtime CPU | OpenVINO CPU | ONNX Runtime CUDA |
|---|---|---|---|
| regions (reference 9,845) | 9,845 | 9,845 | 9,845 |
| lost + added + reclassified | 0 | 0 | 0 |
| identical coordinates | 9,841 | 9,838 | 9,838 |
| off by one pixel | 4 | 7 | 7 |
| off by more than one pixel | 0 | 0 | 0 |
| reading-order swaps | 0 | 0 | 0 |
| pages identical in every region | 466 | 464 | 463 |
| largest score difference | 2.8e-4 | 1.8e-4 | 4.2e-4 |

The one-pixel differences are coordinates within float rounding of a half-pixel boundary.

**Same accuracy as official Paddle on PaddleX's own demo dataset.** `det_layout_examples`, the layout dataset of the
PaddleX documentation (110 annotated Chinese pages, 1,185 boxes, the 10 CDLA classes; figure and table captions
evaluated together since V4 has one caption class), with this model file on every runtime:

| | official Paddle (V100) | ONNX Runtime CUDA | ONNX Runtime CPU | OpenVINO CPU |
|---|---|---|---|---|
| regions returned | 2,414 | 2,414 | 2,414 | 2,414 |
| lost + added + reclassified / reading-order swaps | | 0 / 0 | 0 / 0 | 0 / 0 |
| identical coordinates (off by one pixel) | | 2,413 (1) | 2,413 (1) | 2,413 (1) |
| mAP@0.50:0.95 / mAP@0.50 / recall@0.50 (%) | 36.18 / 65.35 / 83.52 | 36.18 / 65.35 / 83.52 | 36.18 / 65.35 / 83.52 | 36.18 / 65.35 / 83.52 |

**Speed.** One page at a time, from decoding to regions, medians of three interleaved rounds on one machine (NVIDIA
V100-SXM2 16 GB; Intel Xeon E5-2696 v4). The baseline is PaddleX's official Python API (`create_model` + `predict`);
no released PaddleX contains PP-DocLayoutV4 yet, so it runs PP-DocLayoutV3, the same family at the same input size.

| | V100 (pages/s) | Xeon, one socket (s/page) |
|---|---|---|
| PaddleX API, PP-DocLayoutV3 (CPU: its defaults, 10 threads) | 10.9 | 6.53 |
| this package, ONNX Runtime (CPU: 8 threads) | 14.4 | 4.61 |
| this package, OpenVINO (8 threads) | | 4.80 |

GPU processes run on the GPU's own CPU socket (`numactl --cpunodebind=0 --membind=0` on this two-socket machine):
unpinned, Paddle's threads spread over both sockets and the API ran at 6.1 to 7.1 pages/s. Speeds on other hardware
differ.

## Model file

`PP-DocLayoutV4.onnx` (153,111,775 bytes) is not stored in this repository; the download link will be added here when
the model file is published. SHA-256:

```
800db25f046af9395f7acde36c51a93fe2fce8019cfbb1bacb5a663d83a4c233
```

The model file is the official PP-DocLayoutV4 inference graph exported to ONNX (opset 17, FP32) with added operators
that leave every output unchanged (checked bit for bit on 32 pages with ONNX Runtime CPU, OpenVINO CPU and ONNX
Runtime CUDA).

## License

Code: Apache License 2.0 (see `LICENSE`). The reading-order decoding follows PaddleX (Apache-2.0, see `NOTICE`).
PP-DocLayoutV4 is a model by the PaddlePaddle team; the model file is subject to its upstream terms.
