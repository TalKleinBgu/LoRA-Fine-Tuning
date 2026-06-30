"""
Dependency-free open-book retrieval for the Sherlock QA eval.

Why this exists: the held-out questions are *closed-book* in the prompt (the model
must recall facts from its weights), which caps EM/F1. Open-book QA gives the model
the relevant passage and asks it to *extract* the answer -- exactly what SQuAD-style
EM/token-F1 is designed to score. This module chunks the cleaned Sherlock corpus and
ranks chunks per question with BM25 (Okapi), implemented in pure Python so it needs
no extra packages (rank_bm25 / sklearn are not installed in this env).
"""
from __future__ import annotations
import re
import math
import pickle
from collections import Counter

from . import config

_WORD = re.compile(r"[a-z0-9]+")


def _tok(s: str) -> list[str]:
    return _WORD.findall(s.lower())


def load_corpus() -> list[dict]:
    return pickle.load(open(config.CLEANED_BOOKS_PKL, "rb"))


def chunk_corpus(books: list[dict] | None = None, *, size: int = 180,
                 overlap: int = 60) -> list[dict]:
    """Sliding-window word chunks across every book.

    overlap < size guarantees a fact near a window boundary still lands wholly
    inside some chunk. Each chunk keeps its book title for the prompt header.
    """
    books = books if books is not None else load_corpus()
    step = size - overlap
    chunks = []
    for b in books:
        words = b["text"].split()
        for start in range(0, max(1, len(words)), step):
            piece = words[start:start + size]
            if not piece:
                break
            chunks.append({"book": b["title"], "text": " ".join(piece)})
            if start + size >= len(words):
                break
    return chunks


class BM25:
    """Okapi BM25 over pre-chunked passages."""

    def __init__(self, chunks: list[dict], *, k1: float = 1.5, b: float = 0.75):
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.docs = [_tok(c["text"]) for c in chunks]
        self.lens = [len(d) for d in self.docs]
        self.avgdl = (sum(self.lens) / len(self.lens)) if self.lens else 0.0
        self.tfs = [Counter(d) for d in self.docs]
        df: Counter = Counter()
        for d in self.tfs:
            df.update(d.keys())
        n = len(self.docs)
        # BM25+ style idf, floored at 0 so common terms can't go negative.
        self.idf = {t: max(0.0, math.log((n - f + 0.5) / (f + 0.5) + 1.0))
                    for t, f in df.items()}

    def _score(self, q_terms: list[str], i: int) -> float:
        tf, dl = self.tfs[i], self.lens[i]
        s = 0.0
        for t in q_terms:
            f = tf.get(t)
            if not f:
                continue
            denom = f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            s += self.idf.get(t, 0.0) * (f * (self.k1 + 1)) / denom
        return s

    def topk(self, query: str, k: int = 3) -> list[dict]:
        q = _tok(query)
        scored = sorted(range(len(self.docs)),
                        key=lambda i: self._score(q, i), reverse=True)
        return [self.chunks[i] for i in scored[:k]]


def build_context(bm25: BM25, question: str, *, k: int = 3,
                  max_chars: int = 2400) -> str:
    """Concatenate the top-k retrieved passages into a single context block."""
    parts = [c["text"] for c in bm25.topk(question, k=k)]
    ctx = "\n\n---\n\n".join(parts)
    return ctx[:max_chars]
