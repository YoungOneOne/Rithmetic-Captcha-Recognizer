# Arithmetic CAPTCHA Recognizer

English | [简体中文](README.zh-CN.md)

A lightweight arithmetic CAPTCHA recognition project for automatically recognizing BJTU academic system login CAPTCHAs. It supports PyTorch training, ONNX export and inference, data labeling, and model consistency verification.

## Features

- Recognizes digits and the symbols `+`, `-`, `x`, and `=`
- Uses `130 × 42` input images
- Recognizes up to 6 characters
- Deduplicates images by content before splitting training, validation, and test sets
- Supports PyTorch and ONNX Runtime
- Includes 300 sample images and pretrained models
- Provides a GUI labeling tool and error-sample archiving

## Project Structure

```text
├─ data/
│  ├─ samples/             Labeled sample images
│  └─ hard/                Hard and pending-correction images
├─ models/                 PyTorch and ONNX models
├─ src/captcha_recognizer/ Core source code
├─ tests/                  Unit tests
├─ pyproject.toml          Project and dependency configuration
└─ LICENSE                 MIT License
```

## Installation

Python 3.10 or later is required. Run this command from the project root:

```powershell
pip install -e ".[train]"
```

## Usage

```powershell
# Recognize an image
captcha-predict "data/samples/10+1=_3d1724fc631f35c6df9111bf37e9fb93082f71c6.png"

# Train and export to ONNX
captcha-train --epochs 30 --batch-size 32

# Verify the PyTorch and ONNX models
captcha-verify

# Correct misclassified images
captcha-label data/hard
```

Misclassified images found during verification are automatically copied to `data/hard`.

## Dataset Format

Labeled images use the following filename format:

```text
ground-truth-expression_unique-ID.png
```

Examples:

```text
8+9=_abc123.png
10-7=_def456.png
6x8=_789abc.png
```

Misclassified images awaiting manual correction use this format:

```text
model-prediction__W__unique-ID.png
```

Files containing `__W__` are excluded from training until they are corrected with the labeling tool.

## Model

The model is a fixed-length, multi-head CNN:

```text
Input [N, 3, 42, 130]
→ 4 × Conv + BatchNorm + ReLU + MaxPool
→ 128-dimensional fully connected features
→ 6 character classification heads
→ Output [N, 6, 15]
```

Character vocabulary:

```text
0123456789+-x=_
```

The included ONNX model uses Opset 18. The pretrained models achieved the following results on an internal held-out test set:

- PyTorch full-expression accuracy: 99.7442% (780/782)
- ONNX full-expression accuracy: 99.7442% (780/782)
- Prediction agreement between both backends: 100%

The repository contains only 300 sample images, so the pretrained weights cannot be reproduced exactly using the public samples alone. Accuracy may also decrease with different fonts, backgrounds, noise, or layouts.

