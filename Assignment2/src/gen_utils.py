"""
Synthetic data generation via the Gemini free API.

Design principle (assignment requirement): questions MUST be grounded in actual
book passages, never drawn from the LLM's internal memory. We therefore sample a
passage from the cleaned Sherlock corpus, hand it to Gemini as the ONLY context,
and ask for closed (short, checkable) QA pairs anchored in that passage.
"""
from __future__ import annotations
import os
import re
import json
import pickle
import random
import hashlib
import time
from collections import deque
from pathlib import Path

from . import config

# Categories we ask Gemini to produce (closed, easy to score with F1/EM)
GEN_CATEGORIES = ["specific_detail", "factual_recall", "multi_hop", "unanswerable"]

SYSTEM_TMPL = ("You are an expert on the Sherlock Holmes canon by Arthur Conan Doyle. "
               "Answer questions based on: {book}.")

PROMPT_TMPL = """You are building a CLOSED-question QA dataset grounded ONLY in the passage below.

BOOK: {book}
PASSAGE:
\"\"\"
{passage}
\"\"\"

Generate {n} question-answer pairs that satisfy ALL of:
- The question is answerable using ONLY the passage above (do NOT use outside knowledge).
- EXTRACTIVE: the answer MUST be a verbatim substring copied from the passage,
  as short as possible (a name, place, object, number, or phrase of <= 8 words).
  Do NOT paraphrase, summarize, or prepend words like "In" / "The answer is".
- Prefer category "{category}". For "unanswerable", write a plausible question about the book
  whose answer is NOT in the passage, and set "answer" to exactly "Unanswerable".
- Do not ask meta questions about the passage ("what is this passage about"); ask about content.

Return ONLY a JSON array, no prose, each item:
{{"question": "...", "answer": "...", "category": "{category}"}}"""


def load_books() -> list[dict]:
    return pickle.load(open(config.CLEANED_BOOKS_PKL, "rb"))


def sample_passage(book_text: str, rng: random.Random,
                   min_words: int = 180, max_words: int = 320) -> str:
    """Take a contiguous word window from somewhere inside the book."""
    words = book_text.split()
    if len(words) <= max_words:
        return book_text
    n = rng.randint(min_words, max_words)
    start = rng.randint(0, len(words) - n)
    return " ".join(words[start:start + n])


def _get_client():
    """Lazily build a google-genai client. Requires GEMINI_API_KEY."""
    from google import genai  # google-genai SDK
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise RuntimeError("GEMINI_API_KEY not set in environment.")
    return genai.Client(api_key=key)


def _parse_json_array(text: str) -> list[dict]:
    """Robustly extract a JSON array from a model response."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    m = re.search(r"\[.*\]", text, flags=re.DOTALL)
    if not m:
        return []
    try:
        return json.loads(m.group(0))
    except Exception:
        return []


def _valid_pair(p: dict) -> bool:
    q, a = str(p.get("question", "")).strip(), str(p.get("answer", "")).strip()
    if not q or not a:
        return False
    if len(a.split()) > 12:          # keep answers closed/short
        return False
    if not q.endswith("?") and "?" not in q:
        return False
    return True


def _norm(s: str) -> str:
    """Loose normalization for substring grounding checks (case/space/punct)."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def _is_extractive(answer: str, passage: str) -> bool:
    """True if the answer is (essentially) a verbatim span of the passage.

    This is the grounding gate: it enforces the class rule operationally — a pair
    survives only if its answer is actually IN the source text, never the model's
    memory. Extractive answers are what make open-book EM/token-F1 achievable.
    """
    return _norm(answer) in _norm(passage)


def _wait_for_rate_limit(request_times: deque, rpm: int = 15) -> None:
    """Block until a new request can be sent without exceeding `rpm` per minute."""
    now = time.time()
    # Drop timestamps older than 60 s
    while request_times and now - request_times[0] >= 60.0:
        request_times.popleft()
    if len(request_times) >= rpm:
        wait = 60.0 - (now - request_times[0]) + 0.2
        print(f"  [rate limit] {len(request_times)}/{rpm} rpm reached — waiting {wait:.1f}s …")
        time.sleep(wait)
    request_times.append(time.time())


def generate_dataset(target: int = 90, model: str = "gemini-3.1-flash-lite",
                     per_call: int = 3, seed: int = config.SEED,
                     rpm: int = 15) -> list[dict]:
    """Generate >= `target` validated, deduplicated, grounded QA records.

    Returns enriched records (same shape as data_utils.load_messages_jsonl rows,
    minus the parsed-split field), tagged source='gemini_generated'.
    Rate-limited to `rpm` requests per minute (Gemini free-tier default: 15).
    """
    client = _get_client()
    rng = random.Random(seed)
    books = load_books()
    request_times: deque = deque()

    out, seen = [], set()
    attempts = 0
    while len(out) < target and attempts < target * 4:
        attempts += 1
        book = rng.choice(books)
        category = rng.choice(GEN_CATEGORIES)
        passage = sample_passage(book["text"], rng)
        prompt = PROMPT_TMPL.format(book=book["title"], passage=passage,
                                    n=per_call, category=category)
        _wait_for_rate_limit(request_times, rpm)
        try:
            resp = client.models.generate_content(model=model, contents=prompt)
            pairs = _parse_json_array(resp.text)
        except Exception as e:
            print(f"[warn] gen call failed ({e}); retrying")
            # on error back off for one full rate-limit window
            time.sleep(60.0 / rpm * 2)
            continue

        for p in pairs:
            if not _valid_pair(p):
                continue
            q = p["question"].strip()
            h = hashlib.sha1(q.lower().encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            cat = p.get("category", category)
            ans = p["answer"].strip()
            # Grounding gate: keep only answers that are verbatim spans of the
            # passage (the class rule, enforced). "unanswerable" is exempt.
            is_unans = cat == "unanswerable" or ans.lower() == "unanswerable"
            if not is_unans and not _is_extractive(ans, passage):
                continue
            sys = SYSTEM_TMPL.format(book=book["title"])
            out.append({
                "messages": [
                    {"role": "system", "content": sys},
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": ans},
                ],
                "system": sys,
                "question": q,
                "answer": ans,
                # store the grounding passage -> oracle open-book context at eval
                "context": passage,
                "book": book["title"],
                "category": cat,
                "source": "gemini_generated",
                "split": None,
                "alt_answers": [],
                "qhash": h,
            })
            if len(out) >= target:
                break
        if len(out) % 15 == 0 and out:
            print(f"  generated {len(out)}/{target} (attempt {attempts})")
    print(f"[done] generated {len(out)} pairs in {attempts} attempts")
    return out
