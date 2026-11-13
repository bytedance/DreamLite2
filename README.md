# DreamLite2 Minimal Inference Code

This directory contains the core DreamLite2 v2.7.3 inference code. It provides a standard 30-step T2I entrypoint, plus T2I, single-image editing, and ordered multi-reference Compose entrypoints.

## Required weights

- A DreamLite2 checkpoint: the standard 20-step model uses `transformer_ema/`.
- A complete Qwen3.5-0.8B directory.
- `taef2.safetensors`.

## Installation

First install the PyTorch build that matches your server. Huawei devices also require matching `torch_npu`, CANN, driver, and firmware versions. Then install the common dependencies:

```bash
python -m pip install -r requirements.txt
```

The validated environment is Python 3.11, PyTorch 2.9.0, torch_npu 2.9.0, Diffusers 0.36.0, and Transformers 5.18.0. Transformers 4.57.3 does not include the `qwen3_5` model implementation and cannot load the Qwen3.5-0.8B model used here.

## Command-line inference

```bash
cd /path/to/DreamLite2_inference

python infer_dreamlite2.py \
  /path/to/dreamlite2-checkpoint \
  --qwen-path /path/to/Qwen3.5-0.8B \
  --taef2-path /path/to/taef2.safetensors \
  --task t2i \
  --prompt "A wide-angle photograph of a lone American bison in a misty geothermal landscape." \
  --output bison.png \
  --device-backend ascend \
  --device cuda:0 \
  --height 1024 \
  --width 1024 \
  --num-steps 20 \
  --guidance-scale 7.5 \
  --rollout-schedule fibo2_native \
  --fibo-scheduler-path /path/to/Fibo-2.0-dev \
  --seed 0
```

Use `--device-backend cuda` on NVIDIA GPUs. On Huawei devices use `--device-backend ascend`; the code loads `torch_npu.contrib.transfer_to_npu` before any device operation.

Single-image editing and multi-image Compose share the same entrypoint and are selected with `--task`. `--text-guidance-scale` and `--image-guidance-scale` default to the benchmark values `EDIT_GUIDANCE_SCALE=4.0` and `IMAGE_GUIDANCE_SCALE=1.5`:

```bash
# Edit: one source image
python infer_dreamlite2.py <checkpoint> \
  --qwen-path /path/to/Qwen3.5-0.8B \
  --taef2-path /path/to/taef2.safetensors \
  --task edit --image source.png \
  --prompt "Make the sky a dramatic sunset." \
  --output edited.png

# Compose: base image plus ordered reference images
python infer_dreamlite2.py <checkpoint> \
  --qwen-path /path/to/Qwen3.5-0.8B \
  --taef2-path /path/to/taef2.safetensors \
  --task compose --image base.png \
  --reference-image ref1.png --reference-image ref2.png \
  --prompt "Place the person from the reference into the base scene." \
  --output composed.png
```
