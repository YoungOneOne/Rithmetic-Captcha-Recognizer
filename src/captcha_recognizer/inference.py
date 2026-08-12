"""ONNX-first inference API and command-line interface."""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from .config import IMAGE_HEIGHT, IMAGE_WIDTH, INDEX_TO_CHAR, ONNX_MODEL_PATH


def evaluate_expression(expression: str) -> int | None:
    expression = expression.replace("=", "").replace("×", "x").strip()
    for operator in ("+", "-", "x", "*"):
        if operator not in expression:
            continue
        parts = expression.split(operator)
        if len(parts) != 2:
            return None
        try:
            left, right = map(int, parts)
        except ValueError:
            return None
        return left + right if operator == "+" else left - right if operator == "-" else left * right
    return None


def decode(indices) -> str:
    return "".join(INDEX_TO_CHAR[int(index)] for index in indices).rstrip("_")


def open_rgb(image_input) -> Image.Image:
    if isinstance(image_input, bytes):
        source = Image.open(BytesIO(image_input))
    elif isinstance(image_input, Image.Image):
        source = image_input
    else:
        source = Image.open(image_input)
    return source.convert("RGB")


class ONNXPredictor:
    def __init__(self, model_path: Path = ONNX_MODEL_PATH):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def predict(self, image_input) -> tuple[str, int | None]:
        image = open_rgb(image_input).resize((IMAGE_WIDTH, IMAGE_HEIGHT))
        array = np.asarray(image, dtype=np.float32) / 255.0
        array = np.transpose((array - 0.5) / 0.5, (2, 0, 1))[None, ...]
        output = self.session.run(None, {self.input_name: array})[0]
        expression = decode(np.argmax(output, axis=2)[0])
        return expression, evaluate_expression(expression)


def main() -> int:
    parser = argparse.ArgumentParser(description="Recognize an arithmetic CAPTCHA")
    parser.add_argument("image", type=Path)
    parser.add_argument("--model", type=Path, default=ONNX_MODEL_PATH)
    args = parser.parse_args()
    if not args.image.is_file():
        parser.error(f"Image not found: {args.image}")
    expression, answer = ONNXPredictor(args.model).predict(args.image)
    print(f"expression: {expression}\nanswer: {answer}")
    return 0 if answer is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
