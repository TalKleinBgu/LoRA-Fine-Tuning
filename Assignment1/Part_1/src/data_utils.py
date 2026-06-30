"""
Data utilities: download from Project Gutenberg, strip headers/footers,
clean special characters, and chunk into training samples.
"""
from __future__ import annotations
import re
import time
from pathlib import Path
from typing import Iterable

import requests


# ============================================================
# Gutenberg header / footer stripping
# ============================================================
# Every Project Gutenberg file has boilerplate at the top
# ("*** START OF THE PROJECT GUTENBERG EBOOK ... ***") and
# at the bottom ("*** END OF THE PROJECT GUTENBERG EBOOK ... ***").
# We must remove these — they are not part of the corpus.

_START_RE = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK[^*]*\*\*\*", re.IGNORECASE)
_END_RE   = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK[^*]*\*\*\*",   re.IGNORECASE)


def strip_gutenberg_boilerplate(text: str) -> str:
    """Remove the Gutenberg license / metadata that wraps the actual book."""
    m_start = _START_RE.search(text)
    m_end = _END_RE.search(text)
    if m_start:
        text = text[m_start.end():]
    if m_end:
        text = text[:m_end.start()]
    return text.strip()


# ============================================================
# Text normalization
# ============================================================
def clean_text(text: str) -> str:
    """
    Light cleaning:
      - normalize line endings
      - replace fancy Unicode quotes/dashes with ASCII equivalents
        (these appear in the Gutenberg files and would create rare tokens)
      - collapse 3+ newlines into 2 (preserves paragraph boundaries)
      - drop carriage returns
    We intentionally keep punctuation and capitalization since the
    Conan-Doyle style is part of what we want the model to learn.
    """
    # Line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Smart quotes / dashes → ASCII
    replacements = {
        "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"',
        "\u2013": "-", "\u2014": "--",
        "\u2026": "...",
        "\u00a0": " ",   # non-breaking space
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)

    # Collapse excessive blank lines, trim trailing whitespace per line
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return text.strip()


# ============================================================
# Download
# ============================================================
def download_book(book_id: int, raw_dir: Path, force: bool = False) -> Path:
    """Download a single Project Gutenberg book to disk. Returns the file path."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / f"pg{book_id}.txt"
    if out_path.exists() and not force:
        return out_path
    url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    # Gutenberg uses UTF-8 with BOM sometimes
    out_path.write_text(resp.text, encoding="utf-8")
    time.sleep(0.5)  # be polite
    return out_path


def download_all_books(books: list[dict], raw_dir: Path, force: bool = False) -> list[dict]:
    """Download every book in `books`. Returns the list augmented with `path` and `n_chars`."""
    out = []
    for b in books:
        path = download_book(b["id"], raw_dir, force=force)
        n_chars = len(path.read_text(encoding="utf-8"))
        out.append({**b, "path": path, "n_chars_raw": n_chars})
    return out


# ============================================================
# Chunking
# ============================================================
def chunk_token_ids(token_ids: list[int], chunk_size: int, stride: int | None = None) -> list[list[int]]:
    """
    Split a long sequence of token IDs into fixed-size chunks.

    If `stride` is None, chunks are non-overlapping (standard CPT recipe).
    If `stride` < chunk_size, chunks overlap — useful when you want each
    token to appear in more than one training context.

    The last partial chunk is dropped if it is shorter than chunk_size //2.
    """
    if stride is None:
        stride = chunk_size
    chunks = []
    i = 0
    while i + chunk_size <= len(token_ids):
        chunks.append(token_ids[i : i + chunk_size])
        i += stride
    # keep a final shorter chunk only if it's at least half full
    tail = token_ids[i:]
    if len(tail) >= chunk_size // 2:
        chunks.append(tail)
    return chunks


# ============================================================
# Build a HF DatasetDict at an arbitrary chunk size
# ============================================================
def build_chunked_dataset(books, val_book_id, tokenizer, chunk_size,
                          strategy: str = "fixed"):
    """
    Re-chunk a list of cleaned books at `chunk_size` tokens and return a
    DatasetDict({'train', 'validation'}).

    Used in the chunk-size ablation (notebook 04) where we want to compare
    chunk_size=256 vs 512 vs 1024 without re-running notebook 01.
    strategy: 'fixed' = fixed window, 'paragraph' = paragraph-aware

    Each `books` entry must have 'id', 'title', and 'text' keys.
    """
    from datasets import Dataset, DatasetDict

    def book_to_chunks(book):
        if strategy == "paragraph":
            ids_chunks = paragraph_aware_chunks(book["text"], tokenizer,
                                                max_length=chunk_size)
        else:
            token_ids = tokenizer(book["text"], add_special_tokens=False)["input_ids"]
            ids_chunks = chunk_token_ids(token_ids, chunk_size=chunk_size)
        return [{"text": tokenizer.decode(c, skip_special_tokens=True),
                 "book": book["title"]} for c in ids_chunks]

    train_rows, val_rows = [], []
    for b in books:
        rows = book_to_chunks(b)
        (val_rows if b["id"] == val_book_id else train_rows).extend(rows)

    return DatasetDict({
        "train":      Dataset.from_list(train_rows),
        "validation": Dataset.from_list(val_rows),
    })

def paragraph_aware_chunks(text, tokenizer, max_length=1024):
    """
    Pack complete paragraphs into chunks up to max_length tokens.
    Never splits a paragraph mid-way.
    """
    normalized = re.sub(r'\n{3,}', '\n\n', text)
    paragraphs = [p.strip() for p in normalized.split('\n\n') if p.strip()]    
    chunks = []
    current_ids = []
    
    for para in paragraphs:
        para_ids = tokenizer(para, add_special_tokens=False)['input_ids']
        
        # פסקה גדולה מדי — חייבים לחתוך אותה (נדיר מאוד)
        if len(para_ids) > max_length:
            # שמור את מה שנצבר עד עכשיו
            if current_ids:
                chunks.append(current_ids)
                current_ids = []
            # חתוך את הפסקה הענקית ל-fixed windows
            for i in range(0, len(para_ids), max_length):
                window = para_ids[i:i+max_length]
                if len(window) >= max_length // 2:
                    chunks.append(window)
            continue
        
        # הפסקה הזו לא נכנסת עם מה שנצבר → שמור chunk, התחל חדש
        if len(current_ids) + len(para_ids) > max_length:
            if current_ids:
                chunks.append(current_ids)
            current_ids = para_ids
        else:
            current_ids = current_ids + para_ids
    
    # tail
    if len(current_ids) >= max_length // 2:
        chunks.append(current_ids)
    
    return chunks