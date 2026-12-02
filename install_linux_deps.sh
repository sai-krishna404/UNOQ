#!/usr/bin/env bash
# Linux (aarch64) extras: openwakeword needs onnxruntime, but its
# Linux dependency tflite-runtime has no aarch64 wheel. We use the
# onnx inference framework (wakeword.py already passes
# inference_framework="onnx"), so tflite is not required.
set -euo pipefail

PY=venv1/bin/pip

"$PY" install --no-deps "openwakeword>=0.6"
"$PY" install onnxruntime scipy
