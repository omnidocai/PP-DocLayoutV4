"""Raw-output check of the exported ONNX graph against Paddle Inference, both on the CPU, same input tensors.

    CUDA_VISIBLE_DEVICES= python check_onnx.py --paddle-dir PP-DocLayoutV4_infer --onnx PP-DocLayoutV4.onnx \
        --pages data/layout_parity_v1/pages --n 24 --threads 8 --out check_onnx.json

Per page (batch 1, the package's preprocessing): output names and shapes, detection rows above score 0.5 matched
by query index (class agreement, score and coordinate differences), and the relation/successor logits over those
queries. Paddle runs with oneDNN off (plain FP32 kernels).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v4_layout as v4  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--paddle-dir", required=True)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--pages", required=True)
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    import paddle.inference as pi
    cfg = pi.Config(f"{args.paddle_dir}/inference.json", f"{args.paddle_dir}/inference.pdiparams")
    cfg.disable_gpu()
    cfg.disable_mkldnn()
    cfg.set_cpu_math_library_num_threads(args.threads)
    cfg.disable_glog_info()
    pred = pi.create_predictor(cfg)
    onnx = v4.V4Onnx(args.onnx, args.threads)
    pages = sorted(Path(args.pages).glob("*.png"))
    pages = pages[::max(1, len(pages) // args.n)][:args.n]  # spread over arXiv and DocLayNet pages
    rep = {"onnx_inputs": onnx.inputs, "onnx_outputs": onnx.outputs, "paddle_outputs": pred.get_output_names(),
           "pages": []}
    worst = dict(score=0.0, coord=0.0, rel=0.0, roor=0.0)
    for p in pages:
        bgr = v4.load_page(str(p), None, 150)
        h, w = bgr.shape[:2]
        rgb = v4.preprocess(bgr)[None]
        t0 = time.perf_counter()
        o = onnx.run(rgb, [(h, w)])
        t1 = time.perf_counter()
        x = np.ascontiguousarray(rgb.transpose(0, 3, 1, 2)).astype(np.float32) * np.float32(1.0 / 255.0)
        feed = {"image": x, "im_shape": np.full((1, 2), 800.0, np.float32),
                "scale_factor": np.array([[800 / h, 800 / w]], np.float32)}
        for name in pred.get_input_names():
            pred.get_input_handle(name).copy_from_cpu(feed[name])
        pred.run()
        q = [pred.get_output_handle(n).copy_to_cpu() for n in pred.get_output_names()]
        t2 = time.perf_counter()
        rec = {"page": p.stem, "onnx_s": round(t1 - t0, 3), "paddle_s": round(t2 - t1, 3),
               "shapes_onnx": [list(a.shape) for a in o], "shapes_paddle": [list(a.shape) for a in q]}

        def above(outs):
            det, num, qi = outs[0], outs[1], outs[2]
            n = int(num[0])
            d = det[:n]
            sel = np.flatnonzero((d[:, 1] > 0.5) & (d[:, 0] > -1))
            return {int(k): row for k, row in zip(qi[0][:n][sel], d[sel])}

        a, b = above(o), above(q)
        common = sorted(set(a) & set(b))
        rec.update(onnx_rows=len(a), paddle_rows=len(b), common=len(common),
                   class_diff=sum(int(a[k][0] != b[k][0]) for k in common))
        if common:
            ds = max(abs(float(a[k][1] - b[k][1])) for k in common)
            dc = max(float(np.max(np.abs(a[k][2:10] - b[k][2:10]))) for k in common)
            ix = np.ix_(common, common)
            dr = float(np.max(np.abs(o[3][0][ix] - q[3][0][ix])))
            do = float(np.max(np.abs(o[4][0][ix] - q[4][0][ix])))
            rec.update(score_max_diff=ds, coord_max_diff_px=dc, rel_max_diff=dr, roor_max_diff=do,
                       roor_sign_flips=int(np.sum((o[4][0][ix] > 0) != (q[4][0][ix] > 0))))
            for key, v in (("score", ds), ("coord", dc), ("rel", dr), ("roor", do)):
                worst[key] = max(worst[key], v)
        rep["pages"].append(rec)
        print(json.dumps(rec), flush=True)
    rep["worst"] = worst
    rep["totals"] = {k: sum(r.get(k, 0) for r in rep["pages"]) for k in
                     ("onnx_rows", "paddle_rows", "common", "class_diff", "roor_sign_flips")}
    rep["median_s"] = {"onnx": float(np.median([r["onnx_s"] for r in rep["pages"]])),
                       "paddle": float(np.median([r["paddle_s"] for r in rep["pages"]]))}
    Path(args.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({"worst": worst, "totals": rep["totals"], "median_s": rep["median_s"]}))


if __name__ == "__main__":
    main()
