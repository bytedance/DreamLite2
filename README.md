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

- A downloaded DreamLite2 directory, such as `models/base` or `models/mobile`, with
  `config.json` and `diffusion_pytorch_model.safetensors` side by side.
- A complete Qwen3.5-0.8B directory.
- `taef2.safetensors`.

## Installation

First install the PyTorch build that matches your server. Huawei devices also require matching `torch_npu`, CANN, driver, and firmware versions. Then install the common dependencies:

```bash
python -m pip install -r requirements.txt
```

## Command-line inference

The number of `--image` arguments selects the task. Use zero for T2I, one for
Edit, or two or more for Compose. For Compose, the first image is the source and
the remaining images are references in the order supplied.

```bash
cd /path/to/dreamlite2_upload

python infer_dreamlite2.py \
  /path/to/models/base \
  --model-variant base \
  --qwen-path /path/to/Qwen3.5-0.8B \
  --taef2-path /path/to/taef2.safetensors \
  --prompt "A wide-angle photograph of a lone American bison in a misty geothermal landscape." \
  --output bison.png \
  --device-backend ascend \
  --device cuda:0 \
  --height 1024 \
  --width 1024 \
  --num-steps 20 \
  --guidance-scale 7.5 \
  --rollout-schedule default \
  --seed 0
```

The Mobile checkpoint defaults to four CFG-free denoising steps.

```bash
python infer_dreamlite2.py \
  /path/to/models/mobile \
  --model-variant mobile \
  --qwen-path /path/to/Qwen3.5-0.8B \
  --taef2-path /path/to/taef2.safetensors \
  --prompt "A cinematic photograph of an astronaut on the moon." \
  --output mobile.png \
  --device-backend ascend \
  --device cuda:0 \
  --rollout-schedule default
```

The Mobile pipeline uses one conditional branch for T2I, Edit, and Compose.
Use `--num-steps` to override the default step count.

Base and Mobile share the default sampling schedule. The CLI and Python API accept the earlier `base_default` spelling as an alias for `default`.

CUDA is the default backend. On Huawei Ascend, pass `--device-backend ascend`
with `--device cuda:0`. The pipeline loads `torch_npu.contrib.transfer_to_npu`
before moving the model components to the device.

For Edit and Compose, `--text-guidance-scale` and `--image-guidance-scale`
default to the benchmark values `4.0` and `1.5`, respectively.

When `--width` and `--height` are omitted, Edit follows the source-image
dimensions and Compose follows the first Base/Source Image dimensions for the
saved output. Both infer at the closest aspect ratio among the 17 built-in
buckets. The source uses the target bucket; each additional reference uses the
closest bucket with the same token count. Results are resized to the exact
requested output dimensions on save. Pass both options together to override
the output size and select the inference bucket by that aspect ratio. Python
Pipeline calls return images at the selected bucket size. T2I continues to
default to 1024×1024.

```bash
# Edit: one source image
python infer_dreamlite2.py /path/to/models/base \
  --qwen-path /path/to/Qwen3.5-0.8B \
  --taef2-path /path/to/taef2.safetensors \
  --image source.png \
  --prompt "Make the sky a dramatic sunset." \
  --output edited.png

# Compose: base image plus ordered reference images
python infer_dreamlite2.py /path/to/models/base \
  --qwen-path /path/to/Qwen3.5-0.8B \
  --taef2-path /path/to/taef2.safetensors \
  --image base.png --image ref1.png --image ref2.png \
  --prompt "Place the person from the reference into the base scene." \
  --output composed.png
```
