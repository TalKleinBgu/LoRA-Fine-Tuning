"""
Evaluation utilities for closed-question QA: SQuAD-style normalization, token-F1,
exact-match accuracy, zero/few-shot prompt construction, generation, and an
optional Gemini LLM-judge rubric for the data-scale experiment.
"""
from __future__ import annotations
import re
import string
import random
from collections import Counter

import torch

from . import config


# ----------------------------------------------------------------------------
# Closed vs. open categories
# ----------------------------------------------------------------------------
# The assignment requires CLOSED questions for EM/accuracy ("so we can assess
# directly using F1 and accuracy"). Several synthetic categories are open-ended
# (paragraph-length gold answers), where exact-match is structurally ~0 and
# token-F1 is only a weak proxy. The closed/open sets live in config (single
# source of truth, shared with the held-out split in data_utils).
CLOSED_CATEGORIES = config.CLOSED_CATEGORIES
OPEN_CATEGORIES = config.OPEN_CATEGORIES

# Per-category generation budget (new tokens). Open categories need room for a
# full paragraph; a 32-token cap truncates them mid-sentence and tanks F1.
MAX_NEW_TOKENS_CLOSED = 64
MAX_NEW_TOKENS_OPEN = 256


def is_closed(rec: dict) -> bool:
    """A record is 'closed' unless its category is explicitly open-ended."""
    return rec.get("category") not in OPEN_CATEGORIES


def max_new_tokens_for(rec: dict) -> int:
    return MAX_NEW_TOKENS_CLOSED if is_closed(rec) else MAX_NEW_TOKENS_OPEN


# ----------------------------------------------------------------------------
# SQuAD-style scoring
# ----------------------------------------------------------------------------
_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def _refs(rec: dict) -> list[str]:
    refs = [rec["answer"]] + list(rec.get("alt_answers", []) or [])
    return [r for r in refs if r and str(r).strip()]


def exact_match(pred: str, rec: dict) -> int:
    p = normalize_answer(pred)
    return int(any(p == normalize_answer(r) for r in _refs(rec)))


def _f1(pred: str, gold: str) -> float:
    pt, gt = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    common = Counter(pt) & Counter(gt)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(pt), same / len(gt)
    return 2 * prec * rec / (prec + rec)


def token_f1(pred: str, rec: dict) -> float:
    return max((_f1(pred, r) for r in _refs(rec)), default=0.0)


# ----------------------------------------------------------------------------
# Prompting (zero-shot and few-shot), using the installed chat template
# ----------------------------------------------------------------------------
# Terse-answer instruction: kills the verbosity penalty (e.g. gold "L.L." vs
# pred "The initials 'L.L.'") that silently zeros EM and dilutes token-F1.
TERSE_INSTR = ("Answer with the shortest exact span only — a name, place, date, "
               "number, or phrase of a few words. No full sentences, no preamble.")

OPENBOOK_USER_TMPL = ("Use ONLY the context below to answer. Copy the answer "
                      "verbatim from the context. If the answer is not in the "
                      "context, reply exactly \"Unanswerable\".\n\n"
                      "Context:\n{ctx}\n\nQuestion: {q}")


def build_messages(rec: dict, shots: list[dict] | None = None, *,
                   context: str | None = None, terse: bool = False) -> list[dict]:
    """Construct a conversational prompt. Few-shot examples are inlined as
    prior user/assistant turns after the system message.

    context : if given, switches to OPEN-BOOK mode — the retrieved passage(s) are
              injected and the model is told to extract the answer from them.
    terse   : append a short-answer instruction to the system prompt (cuts the
              verbosity penalty on EM/F1).
    """
    sys = rec["system"] + (("\n" + TERSE_INSTR) if terse else "")
    msgs = [{"role": "system", "content": sys}]
    for s in (shots or []):
        msgs.append({"role": "user", "content": s["question"]})
        msgs.append({"role": "assistant", "content": s["answer"]})
    user = (OPENBOOK_USER_TMPL.format(ctx=context, q=rec["question"])
            if context is not None else rec["question"])
    msgs.append({"role": "user", "content": user})
    return msgs


def sample_shots(train_recs: list[dict], k: int, rec: dict,
                 seed: int = config.SEED, max_answer_words: int | None = 8) -> list[dict]:
    """Pick k few-shot exemplars, preferring same category, excluding the item.

    max_answer_words : prefer exemplars with SHORT gold answers. Critical finding:
    the provided train answers are verbose (median ~21 words); few-shot with those
    teaches the SFT model to ramble, so 3-shot < zero-shot on EM/F1. Showing short
    exemplars instead demonstrates the terse target format and reverses that."""
    rng = random.Random(seed + hash(rec["qhash"]) % 10_000)
    same = [r for r in train_recs if r["category"] == rec["category"]
            and r["qhash"] != rec["qhash"]]
    if max_answer_words is not None:
        short = [r for r in same if len(r["answer"].split()) <= max_answer_words]
        same = short if len(short) >= k else same
    pool = same if len(same) >= k else train_recs
    return rng.sample(pool, min(k, len(pool)))


# ----------------------------------------------------------------------------
# Generation + format compliance
# ----------------------------------------------------------------------------
def _clean_output(text: str, multiline: bool = False) -> str:
    """Extract the model's answer and strip turn markers.

    For closed questions we keep only the first non-empty line (avoids rambling).
    For open questions (`multiline=True`) we keep the whole answer block so
    paragraph-length responses are scored in full.
    """
    text = text.split("<end_of_turn>")[0]
    text = text.replace("<eos>", "").strip()
    if multiline:
        return "\n".join(ln for ln in text.splitlines() if ln.strip()).strip()
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return ""


@torch.no_grad()
def generate_answer(model, tokenizer, messages: list[dict],
                    max_new_tokens: int = 64, do_sample: bool = False,
                    multiline: bool = False) -> str:
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True)
    enc = tokenizer(prompt, return_tensors="pt").to(model.device)
    out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=do_sample,
                         pad_token_id=tokenizer.pad_token_id)
    gen = out[0][enc["input_ids"].shape[1]:]
    return _clean_output(tokenizer.decode(gen, skip_special_tokens=False),
                         multiline=multiline)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def evaluate_model(model, tokenizer, test_recs: list[dict], *, shots: int = 0,
                   train_recs: list[dict] | None = None,
                   max_new_tokens: int | None = None,
                   do_sample: bool = False, closed_only: bool = True,
                   open_book: bool = False, retriever=None, k: int = 6,
                   terse: bool = False) -> dict:
    """Score a model on the held-out set.

    Per the assignment, evaluation is on CLOSED questions ("so we can assess
    directly using F1 and accuracy"). With `closed_only=True` (default) we filter
    the held-out set to closed categories (factual_recall, specific_detail, ...)
    and report EM + F1 on them. Open-ended categories (summarization,
    style_imitation, ...) are valid TRAINING data but excluded from scoring, since
    exact-match on a paragraph is structurally ~0. Pass `closed_only=False` to
    also score the open subset (reported as `f1_open` / `f1_all`).

    Generation budget is per-category (`max_new_tokens` overrides it if given).
    Format-compliance rule still holds: an empty / non-answer prediction scores 0
    on both EM and F1 (normalize('')==''), so non-following is penalized directly.
    """
    if closed_only:
        test_recs = [r for r in test_recs if is_closed(r)]
    preds, ems, f1s, closed_flags = [], [], [], []
    n_empty = 0
    from . import retrieval as _R  # local import: optional dep path
    for rec in test_recs:
        shot_ex = sample_shots(train_recs or [], shots, rec) if shots else None
        # Open-book: prefer a stored grounding passage (oracle), else retrieve.
        ctx = None
        if open_book:
            ctx = rec.get("context")
            if ctx is None and retriever is not None:
                ctx = _R.build_context(retriever, rec["question"], k=k)
        msgs = build_messages(rec, shot_ex, context=ctx, terse=terse)
        closed = is_closed(rec)
        budget = max_new_tokens if max_new_tokens is not None else max_new_tokens_for(rec)
        pred = generate_answer(model, tokenizer, msgs, max_new_tokens=budget,
                               do_sample=do_sample, multiline=not closed)
        if not pred.strip():
            n_empty += 1
        preds.append({"q": rec["question"], "gold": rec["answer"],
                      "alt": rec.get("alt_answers", []), "pred": pred,
                      "category": rec["category"], "closed": closed})
        ems.append(exact_match(pred, rec))
        f1s.append(token_f1(pred, rec))
        closed_flags.append(closed)

    n = len(test_recs)
    closed_idx = [i for i, c in enumerate(closed_flags) if c]
    open_idx = [i for i, c in enumerate(closed_flags) if not c]

    by_cat = {}
    for cat in sorted({r["category"] for r in test_recs}):
        idx = [i for i, r in enumerate(test_recs) if r["category"] == cat]
        by_cat[cat] = {
            "n": len(idx),
            "closed": all(closed_flags[i] for i in idx),
            "accuracy": _mean([ems[i] for i in idx]),
            "f1": _mean([f1s[i] for i in idx]),
        }
    return {
        "n": n, "shots": shots,
        # headline metrics: closed subset only (what EM/accuracy is valid for)
        "accuracy": _mean([ems[i] for i in closed_idx]),
        "f1": _mean([f1s[i] for i in closed_idx]),
        "n_closed": len(closed_idx),
        # open subset + overall, for context
        "f1_open": _mean([f1s[i] for i in open_idx]),
        "n_open": len(open_idx),
        "accuracy_all": _mean(ems), "f1_all": _mean(f1s),
        "n_empty": n_empty, "by_category": by_cat, "predictions": preds,
    }


# ----------------------------------------------------------------------------
# Optional Gemini LLM-judge rubric (proxy for the assignment's "human-rubric")
# ----------------------------------------------------------------------------
def llm_judge_score(predictions: list[dict], model: str = "gemini-2.0-flash") -> float:
    """Average 0-1 rubric score: 1 if the prediction is a correct, well-formed
    closed answer to the question given the gold answer, else partial/0."""
    from .gen_utils import _get_client, _parse_json_array
    client = _get_client()
    scores = []
    for p in predictions:
        prompt = (f"Question: {p['q']}\nGold answer: {p['gold']}\n"
                  f"Model answer: {p['pred']}\n\n"
                  "Score the model answer 0.0-1.0 for correctness and form "
                  "(1.0=correct & well-formed, 0.5=partially correct, 0.0=wrong/empty). "
                  'Return ONLY JSON: [{"score": <float>}]')
        try:
            arr = _parse_json_array(client.models.generate_content(
                model=model, contents=prompt).text)
            scores.append(float(arr[0]["score"]))
        except Exception:
            scores.append(0.0)
    return sum(scores) / len(scores) if scores else 0.0
