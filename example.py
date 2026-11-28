"""Smallest use of v4_layout as a library: one image in, its layout boxes printed in reading order.

    python example.py page.png                      # CPU (onnxruntime)
    python example.py page.png --device openvino    # Intel CPU / GPU / NPU through OpenVINO
    python example.py page.png --device dml         # Windows: AMD / Intel / NVIDIA GPU through DirectML
    python example.py page.png --device paddle:gpu  # the official Paddle model in PaddlePaddle on an NVIDIA GPU
"""
import argparse
from pathlib import Path

import v4_layout as v4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--model", help="default: v4.find_model()")
    args = ap.parse_args()

    model = v4.open_model(args.model, threads=0, device=args.device)  # load once, reuse for every page
    bgr = v4.load_page(args.image, None, 150)                        # an image file (PDF pages: v4.list_jobs)
    h, w = bgr.shape[:2]
    outputs = model.run(v4.preprocess(bgr)[None], [(h, w)])         # the network
    boxes = v4.postprocess(outputs, 0, h, w, conf=0.5)               # reading order, NMS

    print(f"{Path(args.image).name}: {w}x{h}, {len(boxes)} boxes on {model.backend}")
    for b in boxes:
        x1, y1, x2, y2 = b["box"]
        print(f"{b['read_index']:3d}  {b['class_name']:<18s} {b['conf']:.3f}  ({x1:.0f}, {y1:.0f}) - ({x2:.0f}, {y2:.0f})")


if __name__ == "__main__":
    main()
