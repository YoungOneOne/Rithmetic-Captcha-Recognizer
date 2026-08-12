"""Read-only repository and dataset health check."""

import argparse
import importlib.util
from collections import Counter

from .config import DATA_DIRS, ONNX_MODEL_PATH, PYTORCH_MODEL_PATH
from .data import collect_samples
from .inference import ONNXPredictor


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate the dataset, dependencies, and models")
    parser.parse_args()
    samples, warnings = collect_samples()
    counts = Counter(sample.path.parent.name for sample in samples)
    for directory in DATA_DIRS:
        print(f"{directory.name}: {counts[directory.name]} valid images")
    print(f"unique total: {len(samples)}")
    for warning in warnings:
        print(f"[warning] {warning}")
    modules = ("numpy", "PIL", "onnxruntime", "torch", "torchvision", "onnx")
    missing = [name for name in modules if importlib.util.find_spec(name) is None]
    print(f"dependencies: {'OK' if not missing else 'missing ' + ', '.join(missing)}")
    print(f"PyTorch model: {'OK' if PYTORCH_MODEL_PATH.exists() else 'missing'}")
    print(f"ONNX model: {'OK' if ONNX_MODEL_PATH.exists() else 'missing'}")
    if missing or not samples or not ONNX_MODEL_PATH.exists():
        return 1
    predictor = ONNXPredictor()
    checked = min(20, len(samples))
    correct = sum(predictor.predict(sample.path)[0] == sample.label for sample in samples[:checked])
    print(f"inference smoke test: {correct}/{checked}")
    return 0 if correct == checked else 2


if __name__ == "__main__":
    raise SystemExit(main())
