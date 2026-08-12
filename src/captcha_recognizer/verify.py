"""Compare PyTorch and ONNX predictions on the deterministic test split."""

import argparse
import shutil

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader

from .config import HARD_DATA_DIR, ONNX_MODEL_PATH, PYTORCH_MODEL_PATH
from .data import collect_samples, split_samples
from .inference import decode
from .model import CaptchaCNN
from .train import CaptchaDataset, make_transforms


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify ONNX export against PyTorch")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-archive-errors", action="store_true")
    args = parser.parse_args()
    graph = onnx.load(str(ONNX_MODEL_PATH))
    onnx.checker.check_model(graph)
    opsets = {item.domain or "ai.onnx": item.version for item in graph.opset_import}
    samples, warnings = collect_samples()
    for warning in warnings:
        print(f"[data warning] {warning}")
    _, _, test_samples = split_samples(samples, args.seed)
    _, transform = make_transforms()
    loader = DataLoader(CaptchaDataset(test_samples, transform), args.batch_size)
    model = CaptchaCNN()
    model.load_state_dict(torch.load(PYTORCH_MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()
    session = ort.InferenceSession(str(ONNX_MODEL_PATH), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    total = torch_correct = onnx_correct = matching = offset = 0
    max_difference = 0.0
    errors = []
    with torch.inference_mode():
        for images, targets, _ in loader:
            torch_output = model(images).numpy()
            onnx_output = session.run(None, {name: images.numpy()})[0]
            torch_prediction = torch_output.argmax(axis=2)
            onnx_prediction = onnx_output.argmax(axis=2)
            truth = targets.numpy()
            incorrect = ~np.all(onnx_prediction == truth, axis=1)
            errors.extend(
                (test_samples[offset + i], decode(onnx_prediction[i]))
                for i in np.flatnonzero(incorrect)
            )
            total += len(images)
            offset += len(images)
            torch_correct += np.all(torch_prediction == truth, axis=1).sum()
            onnx_correct += np.all(onnx_prediction == truth, axis=1).sum()
            matching += np.all(torch_prediction == onnx_prediction, axis=1).sum()
            max_difference = max(max_difference, float(np.max(np.abs(torch_output - onnx_output))))
    print(f"ONNX checker=OK opset={opsets}")
    print(f"PyTorch accuracy={torch_correct/total:.4%} ({torch_correct}/{total})")
    print(f"ONNX accuracy={onnx_correct/total:.4%} ({onnx_correct}/{total})")
    print(f"prediction agreement={matching/total:.4%}; max logit error={max_difference:.8f}")
    if not args.no_archive_errors:
        HARD_DATA_DIR.mkdir(parents=True, exist_ok=True)
        for sample, prediction in errors:
            image_id = sample.path.stem.split("_", 1)[1]
            destination = HARD_DATA_DIR / f"{prediction}__W__{image_id}.png"
            if not destination.exists():
                shutil.copy2(sample.path, destination)
                print(f"archived error: {destination.name}")
    return 0 if matching == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
