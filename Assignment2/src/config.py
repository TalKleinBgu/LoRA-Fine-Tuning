"""
Central configuration for Part 2 — SFT on top of the Part 1 LoRA model.
Mirrors the Part 1 src/config.py convention so notebooks stay thin.
"""
from pathlib import Path

# ============================================================
# Paths
# ============================================================
PART2_ROOT = Path(__file__).resolve().parent.parent          # .../Part_2
PROJECT_ROOT = PART2_ROOT.parent                              # .../LLM_Course

DATA_DIR = PART2_ROOT / "data"
OUTPUTS_DIR = PART2_ROOT / "outputs"
REPORTS_DIR = PART2_ROOT / "reports"

# Part 1 artifacts we reuse
PART1_ROOT = PROJECT_ROOT / "Part_1"
PART1_SRC = PART1_ROOT / "src"
CLEANED_BOOKS_PKL = PART1_ROOT / "data" / "processed" / "cleaned_books.pkl"

# Part 1 LoRA checkpoint (the model we build on). NOTE: the saved adapter is the
# 4B / r=8 winner from Part 1 (best_params_config.json), despite Part 1's
# CLAUDE.md prose mentioning 12B/r32. We use the *saved* adapter.
PART1_ADAPTER = PROJECT_ROOT / "Model"

# Provided + generated data files
PROVIDED_JSONL = PART2_ROOT / "sft_train_messages.jsonl"
GENERATED_JSONL = DATA_DIR / "generated_sft.jsonl"
TRAIN_JSONL = DATA_DIR / "train.jsonl"
TEST_JSONL = DATA_DIR / "test.jsonl"
OOD_WIKI_TXT = DATA_DIR / "ood_wiki.txt"

for d in [DATA_DIR, OUTPUTS_DIR, REPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ============================================================
# Model
# ============================================================
MODEL_ID = "google/gemma-3-4b-pt"          # base of the Part 1 adapter
SEED = 42

# ============================================================
# Sherlock Holmes canon — Project Gutenberg IDs (same as Part 1)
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

CATEGORIES = [
    "factual_recall", "specific_detail", "summarization",
    "character_theme", "style_imitation", "multi_hop", "unanswerable",
]

# Closed vs. open categories (single source of truth; used by data_utils for the
# held-out split and by eval_utils for scoring). Closed = short, checkable answer
# -> valid for EM/F1. Open = paragraph-length -> training data only, not scored.
CLOSED_CATEGORIES = {"factual_recall", "specific_detail", "unanswerable", "answerable"}
OPEN_CATEGORIES = {"summarization", "character_theme", "style_imitation", "multi_hop"}

# ============================================================
# Gemma-3 chat template
# ------------------------------------------------------------
# The `-pt` tokenizer ships WITHOUT a chat_template (confirmed: Model/tokenizer_config.json
# has no chat_template field). We set the canonical Gemma-3 template explicitly.
# The {% generation %} block marks assistant tokens so TRL can build a
# response-only loss mask (assistant_only_loss=True).
# ============================================================
GEMMA3_CHAT_TEMPLATE = (
    "{{ bos_token }}"
    "{%- if messages[0]['role'] == 'system' -%}"
    "{%- set system_message = messages[0]['content'] | trim + '\n\n' -%}"
    "{%- set loop_messages = messages[1:] -%}"
    "{%- else -%}"
    "{%- set system_message = '' -%}"
    "{%- set loop_messages = messages -%}"
    "{%- endif -%}"
    "{%- for message in loop_messages -%}"
    "{%- if message['role'] == 'user' -%}"
    "{{ '<start_of_turn>user\n' + (system_message if loop.first else '') + message['content'] | trim + '<end_of_turn>\n' }}"
    "{%- elif message['role'] == 'assistant' -%}"
    "{{ '<start_of_turn>model\n' }}{% generation %}{{ message['content'] | trim + '<end_of_turn>\n' }}{% endgeneration %}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{ '<start_of_turn>model\n' }}{%- endif -%}"
)

# ============================================================
# SFT training defaults (overridable per run)
# ============================================================
MAX_LENGTH = 1024
SFT_DEFAULTS = dict(
    learning_rate=2e-4,
    num_train_epochs=3.0,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    warmup_ratio=0.03,
    lr_scheduler_type="cosine",
    optim="paged_adamw_8bit",
    logging_steps=5,
)

# Fresh LoRA defaults for the main Part 2 SFT adapter
SFT_LORA = dict(rank=16, alpha=32, target_attention=True, target_mlp=True)
