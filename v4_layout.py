"""PP-DocLayoutV4 layout detection on CPUs and GPUs of several makers, from its ONNX graph or from the official Paddle
inference model: images, folders or PDF pages in, one JSON per page out.

    python v4_layout.py page.png scans/ paper.pdf -o out/ [--device cpu] [--vis] [--threads 8] [--workers 1]

--device (the network only; pre- and post-processing are the same numpy / OpenCV code on every device):
  cpu                 onnxruntime CPU (any x86-64 CPU, Intel or AMD)                   pip install onnxruntime
  openvino[:CPU|GPU|NPU|AUTO]  OpenVINO: Intel CPUs, Intel integrated / Arc GPUs, NPUs  pip install openvino
  cuda                onnxruntime CUDA (NVIDIA)                                        pip install onnxruntime-gpu
  dml                 onnxruntime DirectML (Windows 10/11: AMD, Intel or NVIDIA GPUs)  pip install onnxruntime-directml
  migraphx            onnxruntime MIGraphX (AMD Instinct / Radeon on Linux, ROCm)      onnxruntime-migraphx (AMD's build)
  rocm                onnxruntime ROCm (AMD on Linux, older onnxruntime-rocm builds)
  paddle[:cpu|gpu]    PaddlePaddle Inference on the official model folder PP-DocLayoutV4_infer/ (inference.json,
                      inference.pdiparams)                                             pip install paddlepaddle(-gpu)
All in FP32 (OpenVINO is told so: its GPU plugin would otherwise run FP16), so every device gives the official
graph's boxes, up to float rounding.

Each page gives out/<name>.json (one file per image, <name>_p0001.json ... for PDF pages; a name already taken in
this run gets _2, _3 ..., and "source" tells which file it came from):
    {"source", "page", "width", "height", "conf_thres", "device",
     "detections": [{"read_index", "class", "class_name", "conf", "box": [x1, y1, x2, y2], "quad": [[x, y] x 4]}]}
with `box` the region's axis-aligned rectangle in page pixels and `quad` the model's four-point box,
in reading order.

The pipeline on the official V4 graph exported to ONNX:
  pre   cv2 decode, cubic resize to 800 x 800, BGR -> RGB, x / 255, NCHW float32; im_shape 800, scale_factor
        (800 / h, 800 / w);
  post  score threshold, reading order from the relation and successor logits (the PaddleX V4 decode), rectangle
        NMS (0.6 same label / 0.98 other), the official large-image drop, order sort, +0.5 px shift of the 800 x 800
        frame, integer coordinates, read_index 1..n.

Needs numpy, opencv-python-headless and one runtime above; PyMuPDF for PDFs. Portions of the order decode follow
PaddleX (Apache-2.0).
"""
import argparse
import concurrent.futures as cf
import json
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

LABELS = ["abstract", "algorithm", "aside_text", "chart", "content", "display_formula", "doc_title", "figure_title",
          "footer", "footer_image", "footnote", "formula_number", "header", "header_image", "image", "inline_formula",
          "number", "paragraph_title", "reference", "reference_content", "seal", "table", "text", "vertical_text",
          "vision_footnote"]
S = 800
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_MODEL = Path(__file__).resolve().parent / "PP-DocLayoutV4.onnx"
DEFAULT_PADDLE = Path(__file__).resolve().parent / "PP-DocLayoutV4_infer"
# where download_model.py puts the model when this script is installed with pip
MODEL_HOME = Path(os.getenv("PP_DOCLAYOUTV4_HOME") or Path.home() / ".cache" / "pp-doclayoutv4")


def find_model(device="cpu"):
    """PP-DocLayoutV4.onnx (or the Paddle folder PP-DocLayoutV4_infer/ for --device paddle) in the current folder,
    beside this script or in MODEL_HOME; None when it is in none of them."""
    name = DEFAULT_PADDLE.name if device.partition(":")[0] == "paddle" else DEFAULT_MODEL.name
    for d in (Path.cwd(), Path(__file__).resolve().parent, MODEL_HOME):
        if (d / name).exists():
            return d / name
    return None


# ---------------------------------------------------------------- model

DEVICES = ("cpu", "openvino", "cuda", "dml", "migraphx", "rocm", "paddle")
_ORT = {  # device -> onnxruntime provider (with its options), the package that has it
    "cpu": ("CPUExecutionProvider", {}, "onnxruntime"),
    "cuda": ("CUDAExecutionProvider", {"device_id": 0}, "onnxruntime-gpu"),
    "dml": ("DmlExecutionProvider", {"device_id": 0}, "onnxruntime-directml"),
    "migraphx": ("MIGraphXExecutionProvider", {"device_id": 0}, "onnxruntime-migraphx (AMD's build)"),
    "rocm": ("ROCMExecutionProvider", {"device_id": 0}, "onnxruntime-rocm (AMD's build)"),
}


class V4Onnx:
    """The official V4 graph on one device (see the module's --device list), FP32."""

    def __init__(self, model_path, threads=0, device="cpu"):
        kind, _, target = device.partition(":")
        if kind not in DEVICES:
            sys.exit(f"unknown device {device!r}: one of {', '.join(DEVICES)} (openvino may name a device: openvino:GPU)")
        if kind == "paddle":
            sys.exit("--device paddle runs the Paddle model folder: use open_model() or V4Paddle")
        self.device = device
        if kind == "openvino":
            import openvino as ov
            core = ov.Core()
            target = (target or "CPU").upper()
            # FP32 throughout (the GPU plugin defaults to FP16 and newer CPUs to BF16)
            config = {"INFERENCE_PRECISION_HINT": "f32", "PERFORMANCE_HINT": "LATENCY"}
            if threads > 0 and target == "CPU":
                config["INFERENCE_NUM_THREADS"] = threads
            self._ov = core.compile_model(core.read_model(str(model_path)), target, config)
            self._req = self._ov.create_infer_request()
            self.inputs = [p.get_any_name() for p in self._ov.inputs]
            self.outputs = [p.get_any_name() for p in self._ov.outputs]
            self.backend = f"openvino {ov.__version__} {target}"
            return
        import onnxruntime as ort
        provider, options, package = _ORT[kind]
        if provider not in ort.get_available_providers():
            sys.exit(f"--device {kind} needs {provider}, which this onnxruntime does not have "
                     f"({', '.join(ort.get_available_providers())}): pip install {package}")
        so = ort.SessionOptions()
        level = {"all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
                 "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
                 "basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
                 "disable": ort.GraphOptimizationLevel.ORT_DISABLE_ALL}
        so.graph_optimization_level = level[os.getenv("V4_GRAPH_OPT", "all")]
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        if threads > 0:
            so.intra_op_num_threads = threads
        if kind == "dml":  # DirectML runs sequentially without memory-pattern planning
            so.enable_mem_pattern = False
        so.log_severity_level = 3
        options = dict(options)
        if kind == "cuda" and os.getenv("V4_CUDA_CONV_SEARCH"):  # cuDNN algorithm choice: EXHAUSTIVE, HEURISTIC, DEFAULT
            options["cudnn_conv_algo_search"] = os.environ["V4_CUDA_CONV_SEARCH"]
        if kind == "cuda" and os.getenv("V4_CUDA_MAX_WORKSPACE"):  # 0: cuDNN limited to a small workspace
            options["cudnn_conv_use_max_workspace"] = os.environ["V4_CUDA_MAX_WORKSPACE"]
        providers = [(provider, options)] + ([] if kind == "cpu" else ["CPUExecutionProvider"])
        self.sess = ort.InferenceSession(str(model_path), so, providers=providers)
        self.inputs = [i.name for i in self.sess.get_inputs()]
        self.outputs = [o.name for o in self.sess.get_outputs()]
        self.backend = f"onnxruntime {ort.__version__} {self.sess.get_providers()[0]}"

    def run(self, rgb800, sizes):
        """rgb800 [b, 800, 800, 3] uint8; sizes [(h, w)] -> the graph's outputs (det, num, query index, rel, roor...)."""
        x = np.ascontiguousarray(rgb800.transpose(0, 3, 1, 2)).astype(np.float32) * np.float32(1.0 / 255.0)
        b = len(sizes)
        feed = {"image": x,
                "im_shape": np.full((b, 2), float(S), np.float32),
                "scale_factor": np.array([[S / h, S / w] for h, w in sizes], np.float32)}
        feed = {k: feed[k] for k in self.inputs}
        if hasattr(self, "_req"):
            self._req.infer(feed)
            return [self._req.get_output_tensor(i).data.copy() for i in range(len(self._ov.outputs))]
        return self.sess.run(None, feed)


class V4Paddle:
    """The official V4 inference model (PP-DocLayoutV4_infer/) in PaddlePaddle Inference, FP32: paddle (CPU, plain
    FP32 kernels: Paddle's oneDNN backend cannot run this graph) or paddle:gpu."""

    def __init__(self, model_dir, threads=0, device="paddle"):
        try:
            import paddle
            import paddle.inference as pi
        except ImportError:
            sys.exit("--device paddle needs PaddlePaddle 3: pip install paddlepaddle (CPU) or paddlepaddle-gpu (see "
                     "requirements-paddle-gpu.txt)")
        target = (device.partition(":")[2] or "cpu").lower()
        if target not in ("cpu", "gpu"):
            sys.exit(f"unknown device {device!r}: paddle, paddle:cpu or paddle:gpu")
        d = Path(model_dir)
        cfg = pi.Config(str(d / "inference.json"), str(d / "inference.pdiparams"))
        if target == "gpu":
            cfg.enable_use_gpu(2000, 0)
        else:
            cfg.disable_gpu()
            cfg.disable_mkldnn()
            if threads > 0:
                cfg.set_cpu_math_library_num_threads(threads)
        cfg.disable_glog_info()
        self.pred = pi.create_predictor(cfg)
        self.device = f"paddle:{target}"
        self.backend = f"paddle {paddle.__version__} {target}"

    def run(self, rgb800, sizes):
        """Same inputs and outputs as V4Onnx.run."""
        x = np.ascontiguousarray(rgb800.transpose(0, 3, 1, 2)).astype(np.float32) * np.float32(1.0 / 255.0)
        b = len(sizes)
        feed = {"image": x,
                "im_shape": np.full((b, 2), float(S), np.float32),
                "scale_factor": np.array([[S / h, S / w] for h, w in sizes], np.float32)}
        for name in self.pred.get_input_names():
            self.pred.get_input_handle(name).copy_from_cpu(feed[name])
        self.pred.run()
        return [self.pred.get_output_handle(n).copy_to_cpu() for n in self.pred.get_output_names()]


def open_model(model=None, threads=0, device="cpu"):
    """V4Paddle for paddle[:cpu|gpu], else V4Onnx; model defaults to find_model()."""
    if device.partition(":")[0] == "paddle":
        return V4Paddle(model or find_model(device) or DEFAULT_PADDLE, threads, device)
    return V4Onnx(model or find_model(device) or DEFAULT_MODEL, threads, device)


def preprocess(bgr):
    import cv2
    small = cv2.resize(bgr, (S, S), interpolation=cv2.INTER_CUBIC)
    return cv2.cvtColor(small, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------- reading order (PaddleX V4 decode)

def _remove_cycles(n, edges):
    edges = dict(edges)
    while True:
        graph = defaultdict(list)
        for i, j in edges:
            graph[i].append(j)
        seen, stack, cycle = [False] * n, [False] * n, None

        def dfs(v, path):
            seen[v] = stack[v] = True
            path.append(v)
            for u in graph[v]:
                if not seen[u]:
                    r = dfs(u, path)
                    if r:
                        return r
                elif stack[u]:
                    return path[path.index(u):]
            path.pop()
            stack[v] = False
            return None

        for v in range(n):
            if not seen[v]:
                cycle = dfs(v, [])
                if cycle:
                    break
        if not cycle:
            return list(edges)
        weakest = min(((i, j) for i, j in zip(cycle, cycle[1:] + cycle[:1]) if (i, j) in edges), key=edges.get)
        del edges[weakest]


def _order(rel, roor):
    n = rel.shape[0]
    if n <= 1:
        return np.zeros(n, np.int64)
    cand = roor > 0
    np.fill_diagonal(cand, False)
    dag = _remove_cycles(n, {(int(i), int(j)): float(roor[i, j]) for i, j in zip(*np.nonzero(cand))})
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in dag:
        parent[find(i)] = find(j)
    comps = defaultdict(list)
    for i in range(n):
        comps[find(i)].append(i)
    a = np.exp(-np.abs(rel))
    sc = np.where(rel >= 0, 1 / (1 + a), a / (1 + a))
    np.fill_diagonal(sc, 0)
    votes = sc.sum(0)
    seqs = []
    for comp in comps.values():
        if len(comp) > 1:
            cs = set(comp)
            indeg, g = {c: 0 for c in comp}, defaultdict(list)
            for i, j in dag:
                if i in cs and j in cs:
                    g[i].append(j)
                    indeg[j] += 1
            cand_, seq = sorted(c for c in comp if indeg[c] == 0), []
            while cand_:
                best = max(cand_, key=lambda c: (sum(sc[c][o] for o in cand_ if o != c), -c))
                cand_.remove(best)
                seq.append(best)
                for u in g[best]:
                    indeg[u] -= 1
                    if indeg[u] == 0:
                        cand_.append(u)
        else:
            seq = comp
        seqs.append((float(np.mean(votes[comp])), seq))
    pos = np.zeros(n, np.int64)
    for rank, node in enumerate(v for _, s in sorted(seqs, key=lambda t: t[0]) for v in s):
        pos[node] = rank
    return pos


def _nms(cls, score, box, same=0.6, diff=0.98):
    idx, keep = list(np.argsort(-score)), []
    while idx:
        i = idx.pop(0)
        keep.append(i)
        if not idx:
            break
        b = box[idx]
        x1 = np.maximum(box[i, 0], b[:, 0]); y1 = np.maximum(box[i, 1], b[:, 1])
        x2 = np.minimum(box[i, 2], b[:, 2]); y2 = np.minimum(box[i, 3], b[:, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area = lambda z: (z[..., 2] - z[..., 0]) * (z[..., 3] - z[..., 1])
        iou = inter / (area(box[i]) + area(b) - inter + 1e-9)
        idx = [j for j, v in zip(idx, iou) if v <= (same if cls[j] == cls[i] else diff)]
    return np.array(keep, np.int64)


def model_boxes(rows, qi, rel, roor, h, w):
    """rows [n, 10] (cls, score, quad) above the threshold, qi their query indices, rel/roor over the unique queries
    -> the model's boxes in reading order."""
    if len(rows) == 0:
        return []
    cls = rows[:, 0].astype(np.int64)
    score = rows[:, 1]
    quad = rows[:, 2:10].reshape(-1, 4, 2) + np.array([0.5 * w / S, 0.5 * h / S], np.float32)  # half-pixel shift
    box = np.concatenate([quad.min(1), quad.max(1)], 1)
    uq, inv = np.unique(qi, return_inverse=True)
    order = _order(rel, roor)[inv] if len(uq) > 1 else np.zeros(len(rows), np.int64)
    keep = _nms(cls, score, box)
    cls, score, box, quad, order = cls[keep], score[keep], box[keep], quad[keep], order[keep]
    if len(box) > 1 and 14 in set(cls.tolist()):  # the official drop of a page-sized image box
        thr = 0.82 if w > h else 0.93
        big = (cls == 14) & ((box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1]) > thr * w * h)
        if not big.all():
            cls, score, box, quad, order = cls[~big], score[~big], box[~big], quad[~big], order[~big]
    out = []
    for i in np.argsort(order, kind="stable"):
        x1, y1, x2, y2 = box[i]
        out.append({"cls_id": int(cls[i]), "label": LABELS[cls[i]], "score": float(score[i]),
                    "coordinate": [max(0, int(round(x1))), max(0, int(round(y1))), min(w, int(round(x2))),
                                   min(h, int(round(y2)))],
                    "quad": [[round(float(x), 1), round(float(y), 1)] for x, y in quad[i]]})
    return out


def detections(boxes):
    """The detection fields, read_index 1..n in output order."""
    return [{"read_index": k, "class": b.get("cls_id", -1), "class_name": b["label"], "conf": b["score"],
             "box": b["coordinate"], "quad": b.get("quad")} for k, b in enumerate(boxes, 1)]


def postprocess(outs, k, h, w, conf):
    """Page k of one run's outputs -> its detections."""
    det, num, qi_all, rel_all, roor_all = outs[:5]
    n_before = int(np.sum(num[:k]))
    n = int(num[k])
    d = det[n_before:n_before + n]
    sel = np.flatnonzero((d[:, 1] > conf) & (d[:, 0] > -1))
    q = qi_all[k][:n][sel]
    uq = np.unique(q)
    boxes = model_boxes(d[sel], q, rel_all[k][np.ix_(uq, uq)], roor_all[k][np.ix_(uq, uq)], h, w)
    return detections(boxes)


# ---------------------------------------------------------------- inputs, outputs, visualisation

def _pymupdf():
    try:
        import pymupdf
    except ImportError:  # PyMuPDF before 1.24.3 only has the fitz name
        import fitz as pymupdf
    return pymupdf


def list_jobs(inputs, dpi):
    jobs = []
    for item in inputs:
        p = Path(item)
        files = sorted(f for f in p.rglob("*") if f.suffix.lower() in IMAGE_EXT | {".pdf"}) if p.is_dir() else [p]
        for f in files:
            if f.suffix.lower() == ".pdf":
                pymupdf = _pymupdf()
                try:
                    with pymupdf.open(f) as doc:
                        jobs += [(str(f), i) for i in range(doc.page_count)]
                except Exception:  # unreadable: kept as one job, which fails with the reason when it is loaded
                    jobs.append((str(f), 0))
            elif f.suffix.lower() in IMAGE_EXT:
                jobs.append((str(f), None))
            else:
                print(f"skip {f}: not an image or PDF", file=sys.stderr)
    return jobs


def load_page(src, page, dpi):
    import cv2
    if page is None:
        img = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"cannot decode {src}")
        return img
    with _pymupdf().open(src) as doc:
        pix = doc[page].get_pixmap(dpi=dpi, alpha=False)
    rgb = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)[:, :, :3]
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def page_name(src, page):
    stem = Path(src).stem
    return stem if page is None else f"{stem}_p{page + 1:04d}"


def output_names(jobs):
    """One output name per job: page_name(), with _2, _3 ... when an earlier job of the run already has it (same file
    name in two folders, or page.png and page.jpg). Case is ignored, as Windows and macOS file systems do."""
    names, used = [], set()
    for src, page in jobs:
        base = name = page_name(src, page)
        k = 2
        while name.lower() in used:
            name = f"{base}_{k}"
            k += 1
        used.add(name.lower())
        names.append(name)
    return names


def draw(bgr, dets, path):
    import cv2
    img = bgr.copy()
    for d in dets:
        c = d["class"] if d["class"] >= 0 else 0
        color = tuple(int(v) for v in ((c * 67) % 256, (c * 151 + 80) % 256, (c * 37 + 160) % 256))
        x1, y1, x2, y2 = (int(round(v)) for v in d["box"])
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        tag = f'{d["read_index"]} {d["class_name"]} {d["conf"]:.2f}'
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, max(th + 6, y1)), color, -1)
        cv2.putText(img, tag, (x1 + 2, max(th + 2, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1,
                    cv2.LINE_AA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    buf.tofile(str(path))


_W = {}


def _worker_init(model, threads, device="cpu"):
    import cv2
    cv2.setNumThreads(1)
    _W["model"] = open_model(model, threads, device)


def process(job, name, out_dir, conf, dpi, vis):
    src, page = job
    t0 = time.perf_counter()
    bgr = load_page(src, page, dpi)
    h, w = bgr.shape[:2]
    rgb = preprocess(bgr)[None]
    t1 = time.perf_counter()
    outs = _W["model"].run(rgb, [(h, w)])
    t2 = time.perf_counter()
    dets = postprocess(outs, 0, h, w, conf)
    t3 = time.perf_counter()
    rec = {"source": src, "page": None if page is None else page + 1, "width": w, "height": h, "conf_thres": conf,
           "device": _W["model"].device, "detections": dets}
    (Path(out_dir) / f"{name}.json").write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
    if vis:
        draw(bgr, dets, Path(out_dir) / f"{name}.vis.jpg")
    return name, len(dets), t1 - t0, t2 - t1, t3 - t2


def main():
    ap = argparse.ArgumentParser(description="PP-DocLayoutV4 layout detection on CPUs and GPUs (ONNX or Paddle)")
    ap.add_argument("inputs", nargs="+", help="image files, folders (searched recursively) or PDF files")
    ap.add_argument("-o", "--out", default="v4_out", help="output folder (default v4_out)")
    ap.add_argument("--model", help="ONNX model, or the Paddle model folder for --device paddle (default: "
                                    "PP-DocLayoutV4.onnx or PP-DocLayoutV4_infer/ beside this script)")
    ap.add_argument("--conf", type=float, default=0.5, help="score threshold (default 0.5)")
    ap.add_argument("--device", default="cpu", help="cpu (default), openvino[:CPU|GPU|NPU|AUTO], cuda, dml, migraphx, "
                                                    "rocm or paddle[:cpu|gpu] (see the module's docstring)")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads per worker (0 = the runtime's default)")
    ap.add_argument("--workers", type=int, default=1, help="pages in parallel, one model per worker (default 1)")
    ap.add_argument("--dpi", type=int, default=150, help="PDF render resolution (default 150)")
    ap.add_argument("--vis", action="store_true", help="also write <name>.vis.jpg with the boxes drawn")
    args = ap.parse_args()

    paddle = args.device.partition(":")[0] == "paddle"
    args.model = args.model or str(find_model(args.device) or (DEFAULT_PADDLE if paddle else DEFAULT_MODEL))
    if not Path(args.model).exists():
        kind = "paddle" if paddle else "onnx"
        sys.exit(f"model not found: {args.model} (download it: pp-doclayoutv4-download {kind}, or python "
                 f"download_model.py {kind} in a checkout)")
    jobs = list_jobs(args.inputs, args.dpi)
    if not jobs:
        sys.exit("no images or PDF pages found")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    t_load = time.perf_counter()
    if args.workers <= 1:
        _worker_init(args.model, args.threads, args.device)
    print(f"{len(jobs)} page(s); model {Path(args.model).name}; device {args.device}"
          f"{' (' + _W['model'].backend + ')' if 'model' in _W else ''}; threads {args.threads or 'default'}; "
          f"workers {args.workers}", flush=True)
    t0 = time.perf_counter()
    stats, failed = [], 0

    def report(job, result):
        """Print one page's line; an unreadable page is reported and counted, and the batch goes on."""
        nonlocal failed
        try:
            s = result()
        except Exception as e:
            failed += 1
            page = "" if job[1] is None else f" page {job[1] + 1}"
            print(f"failed {job[0]}{page}: {e}", file=sys.stderr, flush=True)
            return
        stats.append(s)
        print(f"{s[0]}: {s[1]} boxes, {sum(s[2:]):.2f} s", flush=True)

    names = output_names(jobs)
    if args.workers <= 1:
        print(f"model loaded in {t0 - t_load:.1f} s", flush=True)
        for job, name in zip(jobs, names):
            report(job, lambda: process(job, name, args.out, args.conf, args.dpi, args.vis))
    else:
        with cf.ProcessPoolExecutor(args.workers, mp_context=mp.get_context("spawn"), initializer=_worker_init,
                                    initargs=(args.model, args.threads, args.device)) as pool:
            futs = {pool.submit(process, j, n, args.out, args.conf, args.dpi, args.vis): j for j, n in zip(jobs, names)}
            for f in cf.as_completed(futs):
                report(futs[f], f.result)
    if not stats:
        sys.exit(f"no page could be read ({failed} failed)")
    wall = time.perf_counter() - t0
    pre, inf, post = (sum(s[i] for s in stats) / len(stats) for i in (2, 3, 4))
    print(f"done: {len(stats)} page(s) in {wall:.1f} s = {len(stats) / wall:.2f} pages/s; per page pre {pre:.3f} s, "
          f"model {inf:.3f} s, post {post:.3f} s; JSON in {args.out}", flush=True)
    if failed:
        sys.exit(f"{failed} page(s) failed, see above")


if __name__ == "__main__":
    main()
