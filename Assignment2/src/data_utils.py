"""
Data utilities for Part 2 SFT: parse the provided messages JSONL, extract the
`notes` metadata, build a stratified held-out test set, and snapshot the chat
template transformation.
"""
from __future__ import annotations
import json
import re
import hashlib
import random
from pathlib import Path
from collections import defaultdict, Counter

from . import config


# ----------------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------------
def _parse_notes(notes: str) -> dict:
    """Pull structured fields out of the free-text `notes` string.

    Example: "source=LiteraryQA; split=validation; alt_answers=[\"...\"]; category=factual_recall"
    The tokenizer ignores `notes` entirely — it is metadata only.
    """
    out = {}
    m = re.search(r"source=([^;]+)", notes);   out["source"] = m.group(1).strip() if m else None
    m = re.search(r"split=([^;]+)", notes);     out["split"] = m.group(1).strip() if m else None
    m = re.search(r"category=([^;]+)", notes);  out["category"] = m.group(1).strip() if m else None
    # alt_answers is a JSON-ish list; grab the bracketed segment and json.loads it
    alts = []
    for key in ("alt_answers", "alt_answers_nqa"):
        m = re.search(key + r"=(\[.*?\])(?:;|$)", notes)
        if m:
            try:
                alts.extend(json.loads(m.group(1)))
            except Exception:
                pass
    out["alt_answers"] = alts
    return out


def _book_from_system(system_content: str) -> str | None:
    m = re.search(r"based on:\s*(.+?)\.?\s*$", system_content)
    return m.group(1).strip() if m else None


def load_messages_jsonl(path: str | Path) -> list[dict]:
    """Load a messages-format JSONL into enriched records.

    Each record: {messages, system, question, answer, book, category, source,
    split, alt_answers, qhash}.
    """
    recs = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        msgs = obj["messages"]
        roles = {m["role"]: m["content"] for m in msgs}
        meta = _parse_notes(obj.get("notes", ""))
        question = roles.get("user", "")
        recs.append({
            "messages": msgs,
            "system": roles.get("system", ""),
            "question": question,
            "answer": roles.get("assistant", ""),
            "book": _book_from_system(roles.get("system", "")),
            "category": meta["category"],
            "source": meta["source"],
            "split": meta["split"],
            "alt_answers": meta["alt_answers"],
            # grounding passage (open-book oracle context); absent for ungrounded rows
            "context": obj.get("context"),
            "qhash": hashlib.sha1(question.strip().lower().encode()).hexdigest(),
        })
    return recs


def distribution(recs: list[dict], by: str) -> Counter:
    return Counter(r[by] for r in recs)


def crosstab(recs: list[dict], a: str = "category", b: str = "book") -> dict:
    table = defaultdict(Counter)
    for r in recs:
        table[r[a]][r[b]] += 1
    return {k: dict(v) for k, v in table.items()}


# ----------------------------------------------------------------------------
# Stratified held-out split (by category x book), with zero question overlap
# ----------------------------------------------------------------------------
def stratified_split(recs: list[dict], test_per_cell: int = 1,
                     max_test: int = 80, seed: int = config.SEED,
                     eval_categories: set[str] | None = None,
                     max_answer_words: int | None = None,
                     require_grounded: bool = False,
                     sources: set[str] | None = None):
    """Hold out ~`test_per_cell` items from each (category, book) cell.

    Returns (train, test). Guarantees no question hash appears in both splits.
    Records pre-marked split=='validation' (from the starter set) are preferred
    for the test set first.

    `eval_categories` restricts which categories may enter the test set (default
    `config.CLOSED_CATEGORIES`): the assignment evaluates on closed questions, so
    open-ended categories are never held out — they all go to `train`, where they
    still teach summarization/style capabilities. Pass `eval_categories=set()` or
    the full category set to hold out from every category (legacy behaviour).

    `max_answer_words` keeps only genuinely CLOSED answers in the test set: items
    whose gold is longer (verbose/abstractive paragraphs mislabeled as closed)
    stay in train, where EM/F1 can't be computed meaningfully anyway. This is the
    main lever for honest EM/accuracy — a 42-word gold makes exact-match impossible.
    `require_grounded` additionally drops ungrounded rows (e.g. LiteraryQA trivia
    not present in any source text) from the test set.
    `sources` restricts the test set to specific provenance(s), e.g.
    `{"gemini_generated"}` for a 100%-our-own, passage-grounded closed eval set.
    """
    if eval_categories is None:
        eval_categories = config.CLOSED_CATEGORIES

    def _eligible(r: dict) -> bool:
        if sources is not None and r.get("source") not in sources:
            return False
        if max_answer_words is not None and len(r["answer"].split()) > max_answer_words:
            return False
        if require_grounded and r.get("source") == "LiteraryQA":
            return False
        return True

    rng = random.Random(seed)
    cells = defaultdict(list)
    for r in recs:
        cells[(r["category"], r["book"])].append(r)

    test, used_hashes = [], set()
    # prefer pre-marked validation rows
    for (cat, _book), items in cells.items():
        if eval_categories and cat not in eval_categories:
            continue  # open category -> never held out, stays in train
        items = [r for r in items if _eligible(r)]  # closed-form / grounded only
        rng.shuffle(items)
        items.sort(key=lambda r: 0 if r["split"] == "validation" else 1)
        for r in items[:test_per_cell]:
            if len(test) >= max_test:
                break
            test.append(r)
            used_hashes.add(r["qhash"])

    train = [r for r in recs if r["qhash"] not in used_hashes]
    assert not (set(r["qhash"] for r in test) & set(r["qhash"] for r in train)), \
        "train/test question overlap detected"
    return train, test


def write_jsonl(recs: list[dict], path: str | Path):
    """Write back to messages-format JSONL (keeps messages + a compact notes line)."""
    with open(path, "w") as f:
        for r in recs:
            notes = (f"source={r.get('source')}; category={r.get('category')}; "
                     f"alt_answers={json.dumps(r.get('alt_answers', []))}")
            obj = {"messages": r["messages"], "notes": notes}
            if r.get("context"):            # preserve grounding passage if present
                obj["context"] = r["context"]
            f.write(json.dumps(obj) + "\n")


# ----------------------------------------------------------------------------
# Chat template
# ----------------------------------------------------------------------------
def install_chat_template(tokenizer):
    """Set the Gemma-3 chat template (the -pt tokenizer ships without one)."""
    tokenizer.chat_template = config.GEMMA3_CHAT_TEMPLATE
    return tokenizer


def render_example(tokenizer, messages: list[dict], add_generation_prompt: bool = False) -> str:
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt)


def snapshot_chat_template(tokenizer, example_messages: list[dict]) -> dict:
    """Return a before/after snapshot for the report (raw messages -> rendered text
    -> token count -> assistant mask coverage)."""
    rendered = render_example(tokenizer, example_messages)
    enc = tokenizer.apply_chat_template(
        example_messages, tokenize=True, return_dict=True,
        return_assistant_tokens_mask=True)
    mask = enc.get("assistant_masks")
    return {
        "raw_messages": example_messages,
        "rendered_text": rendered,
        "n_tokens": len(enc["input_ids"]),
        "n_assistant_tokens": int(sum(mask)) if mask else None,
    }
