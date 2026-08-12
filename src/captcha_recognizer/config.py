"""Shared paths and model constants."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_DATA_DIR = PROJECT_ROOT / "data" / "samples"
HARD_DATA_DIR = PROJECT_ROOT / "data" / "hard"
DATA_DIRS = (SAMPLE_DATA_DIR, HARD_DATA_DIR)
MODEL_DIR = PROJECT_ROOT / "models"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PYTORCH_MODEL_PATH = MODEL_DIR / "best_model.pth"
ONNX_MODEL_PATH = MODEL_DIR / "best_model.onnx"

CHARS = tuple("0123456789+-x=_")
CHAR_TO_INDEX = {char: index for index, char in enumerate(CHARS)}
INDEX_TO_CHAR = dict(enumerate(CHARS))
NUM_CLASSES = len(CHARS)
MAX_LEN = 6
IMAGE_HEIGHT = 42
IMAGE_WIDTH = 130
LABEL_PATTERN = r"^(?:\d{1,2})[+\-x](?:\d{1,2})=$"

