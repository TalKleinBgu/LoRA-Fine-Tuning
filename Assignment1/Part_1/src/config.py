"""
Central configuration for the Sherlock Holmes Continued Pre-training project.
All paths, model IDs, and shared constants live here.
"""
from pathlib import Path

# ============================================================
# Paths
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
REPORTS_DIR = PROJECT_ROOT / "reports"

for d in [RAW_DIR, PROCESSED_DIR, OUTPUTS_DIR, REPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ============================================================
# Model
# ============================================================
# Gemma-3 *base* checkpoints (pretrained, NOT instruction-tuned).
# For continued pre-training we want the raw base model so we keep
# the autoregressive LM objective consistent with its original training.
MODEL_ID = "google/gemma-3-12b-pt"

# Model-size comparison sweep (notebook 04). Each entry is run with
# IDENTICAL LoRA + training hyper-parameters, so the only variable is
# parameter count. Useful for the "does a bigger model gain more from
# LoRA?" research question.
MODEL_SIZE_SWEEP = [
    {"size": "1B",  "id": "google/gemma-3-1b-pt",  "use_4bit": False},
    {"size": "4B",  "id": "google/gemma-3-4b-pt",  "use_4bit": False},
    {"size": "12B", "id": "google/gemma-3-12b-pt", "use_4bit": False},
]

# ============================================================
# Sherlock Holmes canon — Project Gutenberg IDs
# ============================================================
SHERLOCK_BOOKS = [
    {"id": 244,   "title": "A Study in Scarlet"},
    {"id": 2097,  "title": "The Sign of the Four"},
    {"id": 2852,  "title": "The Hound of the Baskervilles"},
    {"id": 3289,  "title": "The Valley of Fear"},
    {"id": 1661,  "title": "The Adventures of Sherlock Holmes"},
    {"id": 834,   "title": "The Memoirs of Sherlock Holmes"},
    {"id": 108,   "title": "The Return of Sherlock Holmes"},
    {"id": 2350,  "title": "His Last Bow"},
    {"id": 69700, "title": "The Case-Book of Sherlock Holmes"},
]

def gutenberg_url(book_id: int) -> str:
    return f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"

# ============================================================
# Training defaults (overridable per ablation)
# ============================================================
MAX_LENGTH = 1024            # token sequence length
SEED = 42
VAL_FRACTION = 0.05          # ~5% held out — but we use a whole story, not random sentences
