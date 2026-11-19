# DreamLite2 Minimal Inference Code

This directory contains the core DreamLite2 v2.7.3 inference code. It provides separate Base and distilled Mobile pipelines for T2I, single-image editing, and ordered multi-reference Compose.

```text
dreamlite2/
├── __init__.py
├── models/
│   ├── transformer_dreamlite2.py
│   ├── taef2.py
│   ├── taesd.py
│   ├── rope.py
│   └── compat.py
└── pipelines/
    └── dreamlite2/
        ├── pipeline_common.py
        ├── pipeline_dreamlite2.py
        └── pipeline_dreamlite2_mobile.py
```

## Required weights

- A DreamLite2 Base or Mobile checkpoint.
- A complete Qwen3.5-0.8B directory.
- `taef2.safetensors`.

## Installation

First install the PyTorch build that matches your server. Huawei devices also require matching `torch_npu`, CANN, driver, and firmware versions. Then install the common dependencies:

```bash
python -m pip install -r requirements.txt
```

## Command-line inference

```bash
cd /path/to/dreamlite2_upload

python infer_dreamlite2.py \
  /path/to/dreamlite2-checkpoint \
  --model-variant base \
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
  --rollout-schedule base_default \
  --seed 0
```

The Mobile checkpoint uses four CFG-free denoising steps. Select it with:

```bash
python infer_dreamlite2.py \
  /path/to/dreamlite2-mobile \
  --model-variant mobile \
  --qwen-path /path/to/Qwen3.5-0.8B \
  --taef2-path /path/to/taef2.safetensors \
  --task t2i \
  --prompt "A cinematic photograph of an astronaut on the moon." \
  --output mobile.png \
  --device-backend ascend \
  --device cuda:0 \
  --rollout-schedule base_default
```

The Mobile pipeline defaults to four steps and forces T2I/Edit/Compose to one conditional branch. Guidance arguments are not used for Mobile inference.

Use `--device-backend cuda` on NVIDIA GPUs. On Huawei devices use `--device-backend ascend`; the code loads `torch_npu.contrib.transfer_to_npu` before any device operation.

Single-image editing and multi-image Compose share the same entrypoint and are selected with `--task`. `--text-guidance-scale` and `--image-guidance-scale` default to the benchmark values `EDIT_GUIDANCE_SCALE=4.0` and `IMAGE_GUIDANCE_SCALE=1.5`:

When `--width` and `--height` are omitted, Edit follows the source-image
dimensions and Compose follows the first Base/Source Image dimensions. Sizes
that are not multiples of 32 are aligned internally for inference and restored
exactly in the saved image. Pass both options together to override the output
size. T2I continues to default to 1024×1024.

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
