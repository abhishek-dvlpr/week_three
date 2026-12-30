from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
RAW_FILE = BASE_DIR / "data" / "raw" / "raw.jsonl"
TRAIN_FILE = BASE_DIR / "data" / "train.jsonl"
VAL_FILE = BASE_DIR / "data" / "val.jsonl"


MAX_TOKENS = 512     # Longer samples are removed as outliers
TRAIN_ROWS = 1077    # First 1,077 raw rows go to train, the rest to val

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
