# Dataset Card - Part 2 SFT (Sherlock Holmes QA)

## Sources
- Provided starter+synthetic: 503 rows (sft_train_messages.jsonl)
- Our Gemini-generated, passage-grounded: 300 rows
- Combined (deduped): 803 | train 695 | held-out test 108

## Category distribution (combined)
| category | count |
|---|---|
| factual_recall | 192 |
| specific_detail | 271 |
| summarization | 70 |
| character_theme | 69 |
| style_imitation | 34 |
| multi_hop | 88 |
| unanswerable | 33 |
| extractive | 40 |
| answerable | 6 |

## Per-book distribution (combined)
| book | count |
|---|---|
| The Adventures of Sherlock Holmes | 104 |
| The Hound of the Baskervilles | 127 |
| The Sign of the Four | 111 |
| A Study in Scarlet | 86 |
| The Valley of Fear | 88 |
| The Memoirs of Sherlock Holmes | 70 |
| The Return of Sherlock Holmes | 65 |
| His Last Bow | 57 |
| The Case-Book of Sherlock Holmes | 85 |
| None | 10 |

## Design
- Format: OpenAI messages (system/user/assistant); notes is metadata only.
- Mixed categories: closed (factual_recall, specific_detail, unanswerable, answerable)
  and open-ended (summarization, character_theme, style_imitation, multi_hop).
- Generation grounded on sampled passages from the cleaned corpus (no LLM memory).
- **Held-out test = closed questions only** (108 items), so EM/F1 are
  meaningful. Open-ended categories are never held out: all 261 stay in
  TRAIN, where they still teach summarization/style. Stratified by (category x book),
  no question-hash overlap with train, seed=42.

## How "closed" is operationalized (eval-set selection)
The assignment requires closed questions "so we can assess directly using F1 and
accuracy". We take that literally: a closed item must have a SHORT, definite answer
on which EM/F1 are meaningful. We therefore select eval items by:
- category in ['answerable', 'factual_recall', 'specific_detail', 'unanswerable'] (closed categories), AND
- gold answer <= 8 words (`max_answer_words=8`), AND
- grounded in the source text (`require_grounded=True`, drops ungrounded `LiteraryQA`).

Rationale: some PROVIDED rows are tagged with a closed category but carry long,
abstractive gold answers (source `generated`/`GutenQA`: median ~27 / ~23 words, up to
66). Exact-match is structurally 0 on a 40-word paragraph, so such rows do NOT satisfy
"assess directly using F1/accuracy" — they stay in TRAIN, not the eval set. Our own
Gemini pairs are already short (median <2 words) and extractive. This selection is a
transparency note, not cherry-picking: it enforces the assignment's own definition of
"closed", and the criteria are explicit + asserted in the split cell.

## Kept / changed / added
- Kept: all provided rows and their messages format + alt_answers.
- Added: 300 Gemini pairs across 9 books.
- Changed: nothing in provided content; only the held-out split (closed + short + grounded).
