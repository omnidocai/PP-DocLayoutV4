#!/bin/bash
# One command: the first run makes .venv-<runtime> beside this script and installs requirements.txt plus
# requirements-<runtime>.txt (pip honours PIP_INDEX_URL, e.g. a mirror), then every run calls v4_layout.py.
#   bash run.sh page.png scans/ paper.pdf -o out/ --vis                    # CPU
#   V4_RUNTIME=openvino bash run.sh scans/ -o out/ --device openvino        # Intel CPU / GPU / NPU
#   V4_RUNTIME=cuda bash run.sh scans/ -o out/ --device cuda                # NVIDIA
#   V4_RUNTIME=paddle-gpu bash run.sh scans/ -o out/ --device paddle:gpu    # official Paddle model, NVIDIA
# AMD GPUs on Linux: install AMD's onnxruntime build into the venv yourself (README), then --device migraphx.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
RUNTIME=${V4_RUNTIME:-cpu}
VENV="$HERE/.venv-$RUNTIME"
if [ ! -f "$VENV/.installed" ]; then
    "${PYTHON:-python3}" -m venv "$VENV"
    "$VENV/bin/python" -m pip install -q -r "$HERE/requirements.txt"
    if [ -f "$HERE/requirements-$RUNTIME.txt" ]; then
        "$VENV/bin/python" -m pip install -q -r "$HERE/requirements-$RUNTIME.txt"
    fi
    touch "$VENV/.installed"
fi
exec "$VENV/bin/python" "$HERE/v4_layout.py" "$@"
