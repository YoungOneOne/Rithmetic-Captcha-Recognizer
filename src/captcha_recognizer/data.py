"""Dataset validation, content deduplication, and deterministic splitting."""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

from .config import CHARS, DATA_DIRS, LABEL_PATTERN, MAX_LEN


@dataclass(frozen=True)
class Sample:
    path: Path
    label: str
    content_hash: str


T = TypeVar("T")


def normalize_label(value: str) -> str:
    label = value.strip().replace("*", "x").replace("×", "x")
    if label and not label.endswith("="):
        label += "="
    return label


def validate_label(label: str) -> None:
    if not re.fullmatch(LABEL_PATTERN, label):
        raise ValueError(f"Invalid label {label!r}; expected a form such as 8+9= or 10x7=")
    if len(label) > MAX_LEN or any(char not in CHARS for char in label):
        raise ValueError(f"Label exceeds the {MAX_LEN}-character vocabulary: {label!r}")


def label_from_path(path: Path) -> str:
    if "_" not in path.stem:
        raise ValueError(f"Filename has no label prefix: {path.name}")
    label = normalize_label(path.stem.split("_", 1)[0])
    validate_label(label)
    return label


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def collect_samples(directories: Iterable[Path] = DATA_DIRS) -> tuple[list[Sample], list[str]]:
    """Load valid PNG files and deduplicate by bytes; later directories win."""
    by_hash: dict[str, Sample] = {}
    warnings: list[str] = []
    for directory in directories:
        if not directory.exists():
            warnings.append(f"Missing directory, skipped: {directory}")
            continue
        for path in sorted(directory.glob("*.png")):
            if "__W__" in path.name:
                continue
            try:
                label = label_from_path(path)
                content_hash = sha256_file(path)
            except (OSError, ValueError) as exc:
                warnings.append(f"Skipped {path.name}: {exc}")
                continue
            previous = by_hash.get(content_hash)
            if previous and previous.label != label:
                warnings.append(
                    f"Conflicting labels for identical image; using {path.name}: "
                    f"{previous.label!r} -> {label!r}"
                )
            by_hash[content_hash] = Sample(path, label, content_hash)
    return list(by_hash.values()), warnings


def split_samples(
    samples: list[T], seed: int = 42, val_ratio: float = 0.1, test_ratio: float = 0.1
) -> tuple[list[T], list[T], list[T]]:
    if not samples:
        raise ValueError("No usable samples")
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1:
        raise ValueError("Validation and test ratios must be non-negative and sum to less than 1")
    shuffled = list(samples)
    random.Random(seed).shuffle(shuffled)
    test_count = int(len(shuffled) * test_ratio)
    val_count = int(len(shuffled) * val_ratio)
    return (
        shuffled[test_count + val_count :],
        shuffled[test_count : test_count + val_count],
        shuffled[:test_count],
    )

