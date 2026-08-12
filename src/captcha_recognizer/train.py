"""Train, evaluate, checkpoint, and export the classifier."""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from .config import (
    ARTIFACTS_DIR,
    CHAR_TO_INDEX,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    MAX_LEN,
    MODEL_DIR,
    ONNX_MODEL_PATH,
    PYTORCH_MODEL_PATH,
)
from .data import Sample, collect_samples, split_samples
from .model import CaptchaCNN


class CaptchaDataset(Dataset):
    def __init__(self, samples: list[Sample], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        with Image.open(sample.path) as source:
            image = source.convert("RGB")
        padded = sample.label.ljust(MAX_LEN, "_")[:MAX_LEN]
        target = torch.tensor([CHAR_TO_INDEX[char] for char in padded], dtype=torch.long)
        return (self.transform(image) if self.transform else image), target, sample.label


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def make_transforms():
    normalize = transforms.Normalize([0.5] * 3, [0.5] * 3)
    training = transforms.Compose(
        [
            transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),
            transforms.RandomRotation(5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            normalize,
        ]
    )
    evaluation = transforms.Compose(
        [
            transforms.Resize((IMAGE_HEIGHT, IMAGE_WIDTH)),
            transforms.ToTensor(),
            normalize,
        ]
    )
    return training, evaluation


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = correct_chars = correct_words = chars = words = 0
    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, targets, _ in loader:
            images, targets = images.to(device), targets.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            output = model(images)
            loss = sum(criterion(output[:, i], targets[:, i]) for i in range(MAX_LEN))
            if training:
                loss.backward()
                optimizer.step()
            prediction = output.argmax(dim=2)
            loss_sum += loss.item() * images.size(0)
            correct_chars += (prediction == targets).sum().item()
            correct_words += (prediction == targets).all(dim=1).sum().item()
            chars += targets.numel()
            words += targets.size(0)
    return {
        "loss": loss_sum / max(words, 1),
        "char_accuracy": correct_chars / max(chars, 1),
        "word_accuracy": correct_words / max(words, 1),
    }


def export_onnx(model: nn.Module, output_path: Path, device: torch.device) -> None:
    model.eval()
    dummy = torch.randn(1, 3, IMAGE_HEIGHT, IMAGE_WIDTH, device=device)
    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
        opset_version=18,
        dynamo=False,
    )
    import onnx

    onnx.checker.check_model(onnx.load(str(output_path)))


def parse_args():
    parser = argparse.ArgumentParser(description="Train the arithmetic CAPTCHA classifier")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--dry-run", action="store_true", help="Test one small batch without replacing models")
    return parser.parse_args()


def train(args) -> dict:
    set_seed(args.seed)
    samples, warnings = collect_samples()
    for warning in warnings:
        print(f"[data warning] {warning}")
    training, validation, testing = split_samples(samples, args.seed, args.val_ratio, args.test_ratio)
    if not validation or not testing:
        raise ValueError("Validation or test split is empty")
    epochs = 1 if args.dry_run else args.epochs
    if args.dry_run:
        training = training[: args.batch_size]
        validation = validation[: args.batch_size]
        testing = testing[: args.batch_size]
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    print(f"samples={len(samples)} train={len(training)} val={len(validation)} test={len(testing)} device={device}")
    train_transform, eval_transform = make_transforms()
    loaders = {
        "train": DataLoader(CaptchaDataset(training, train_transform), args.batch_size, shuffle=True, num_workers=args.workers),
        "val": DataLoader(CaptchaDataset(validation, eval_transform), args.batch_size, num_workers=args.workers),
        "test": DataLoader(CaptchaDataset(testing, eval_transform), args.batch_size, num_workers=args.workers),
    }
    model = CaptchaCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    best_accuracy = -1.0
    history = []
    for epoch in range(epochs):
        train_metrics = run_epoch(model, loaders["train"], criterion, device, optimizer)
        val_metrics = run_epoch(model, loaders["val"], criterion, device)
        scheduler.step()
        history.append({"epoch": epoch + 1, "train": train_metrics, "val": val_metrics})
        print(f"epoch={epoch+1:02d}/{epochs:02d} loss={train_metrics['loss']:.4f} train={train_metrics['word_accuracy']:.2%} val={val_metrics['word_accuracy']:.2%}")
        if not args.dry_run and val_metrics["word_accuracy"] > best_accuracy:
            best_accuracy = val_metrics["word_accuracy"]
            MODEL_DIR.mkdir(exist_ok=True)
            torch.save(model.state_dict(), PYTORCH_MODEL_PATH)
    if args.dry_run:
        print("Dry run passed; model files were not replaced.")
        return {"dry_run": True}
    model.load_state_dict(torch.load(PYTORCH_MODEL_PATH, map_location=device, weights_only=True))
    test_metrics = run_epoch(model, loaders["test"], criterion, device)
    export_onnx(model, ONNX_MODEL_PATH, device)
    ARTIFACTS_DIR.mkdir(exist_ok=True)
    metrics = {
        "sample_count": len(samples),
        "seed": args.seed,
        "best_val_word_accuracy": best_accuracy,
        "test": test_metrics,
        "history": history,
    }
    (ARTIFACTS_DIR / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"test accuracy={test_metrics['word_accuracy']:.2%}; exported {ONNX_MODEL_PATH}")
    return metrics


def main() -> int:
    train(parse_args())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

