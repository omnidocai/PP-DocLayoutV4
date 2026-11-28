"""Seconds a page, one page at a time (batch 1, as one user runs it), for the official Paddle Inference graph and for
the ONNX graph on each device: the same pages, the same pre- and post-processing (v4_layout.py), only the network
runner changes.

    python bench_devices.py --runner onnx --device openvino:CPU --model PP-DocLayoutV4.onnx --pages DIR --n 32 --out X.json
    python bench_devices.py --runner paddle --paddle-device cpu --mkldnn --paddle-dir PP-DocLayoutV4_infer ...

Per page: network seconds (inputs in, outputs out) and end to end (decode + resize + network + post-processing with
the business rules); after --warmup pages, medians and pages/s over --n pages.
"""
import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4_layout as v4  # noqa: E402


class PaddleRunner:
    """The official graph (PP-DocLayoutV4_infer) in Paddle Inference, FP32."""

    def __init__(self, paddle_dir, device, threads, mkldnn):
        import paddle
        import paddle.inference as pi
        cfg = pi.Config(f"{paddle_dir}/inference.json", f"{paddle_dir}/inference.pdiparams")
        if device == "gpu":
            cfg.enable_use_gpu(2000, 0)
        else:
            cfg.disable_gpu()
            if mkldnn:
                cfg.enable_mkldnn()
            else:
                cfg.disable_mkldnn()
            if threads > 0:
                cfg.set_cpu_math_library_num_threads(threads)
        cfg.disable_glog_info()
        self.pred = pi.create_predictor(cfg)
        self.backend = f"paddle {paddle.__version__} {device}{' oneDNN' if device == 'cpu' and mkldnn else ''}"
        self.device = f"paddle-{device}"

    def run(self, rgb800, sizes):
        x = np.ascontiguousarray(rgb800.transpose(0, 3, 1, 2)).astype(np.float32) * np.float32(1.0 / 255.0)
        b = len(sizes)
        feed = {"image": x, "im_shape": np.full((b, 2), float(v4.S), np.float32),
                "scale_factor": np.array([[v4.S / h, v4.S / w] for h, w in sizes], np.float32)}
        for name in self.pred.get_input_names():
            self.pred.get_input_handle(name).copy_from_cpu(feed[name])
        self.pred.run()
        return [self.pred.get_output_handle(n).copy_to_cpu() for n in self.pred.get_output_names()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runner", choices=("onnx", "paddle"), required=True)
    ap.add_argument("--device", default="cpu", help="onnx: v4_layout.py's --device")
    ap.add_argument("--model", default=str(v4.DEFAULT_MODEL))
    ap.add_argument("--paddle-dir")
    ap.add_argument("--paddle-device", choices=("cpu", "gpu"), default="cpu")
    ap.add_argument("--mkldnn", action="store_true", help="paddle on the CPU with oneDNN (PaddleX's CPU default)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--pages", required=True)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out")
    args = ap.parse_args()
    import cv2
    cv2.setNumThreads(1)
    t = time.perf_counter()
    if args.runner == "paddle":
        model = PaddleRunner(args.paddle_dir, args.paddle_device, args.threads, args.mkldnn)
    else:
        model = v4.V4Onnx(args.model, args.threads, args.device)
    load_s = time.perf_counter() - t
    pages = sorted(Path(args.pages).glob("*.png"))
    pages = pages[::max(1, len(pages) // args.n)][:args.n]
    net, e2e, boxes = [], [], 0
    for i, p in enumerate(pages[:args.warmup] + pages):
        t0 = time.perf_counter()
        bgr = v4.load_page(str(p), None, 150)
        h, w = bgr.shape[:2]
        rgb = v4.preprocess(bgr)[None]
        t1 = time.perf_counter()
        outs = model.run(rgb, [(h, w)])
        t2 = time.perf_counter()
        dets = v4.postprocess(outs, 0, h, w, 0.5)
        t3 = time.perf_counter()
        if i >= args.warmup:
            net.append(t2 - t1)
            e2e.append(t3 - t0)
            boxes += len(dets)
    rep = {"runner": args.runner, "device": getattr(model, "device", args.device), "backend": model.backend,
           "threads": args.threads, "host": platform.node(), "cpu_count": os.cpu_count(), "load_s": round(load_s, 1),
           "pages": len(net), "boxes": boxes,
           "network_median_s": round(statistics.median(net), 4), "end_to_end_median_s": round(statistics.median(e2e), 4),
           "pages_per_s": round(len(e2e) / sum(e2e), 2)}
    print(json.dumps(rep), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
