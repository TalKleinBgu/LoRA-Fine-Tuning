# LoRA Fine-Tuning — Sherlock Holmes LLM

Two-part course project on parameter-efficient fine-tuning (LoRA / QLoRA) of
Google's **Gemma-3** models on the Sherlock Holmes canon (Project Gutenberg).

**Assignment 2 builds directly on Assignment 1**: Part 1 produces a domain-adapted
base model via continued pre-training, and Part 2 performs supervised
instruction-tuning (SFT) on top of that adapter.

```
.
├── Assignment1/          # Task 1 — Continued pre-training with LoRA
│   ├── Assignment1_Report.docx
│   └── Part_1/
│       ├── data/         # raw Gutenberg books (+ processed metadata)
│       ├── notebooks/    # 01_data_preparation, 02_memory_estimation, 03_ablations
│       ├── outputs/      # ablation run summaries (json)
│       ├── reports/      # figures, tables, ablation results (png/pdf/csv)
│       └── src/          # config, data_utils, memory_estimate, training_utils
│
└── Assignment2/          # Task 2 — Supervised fine-tuning (SFT) on top of Part 1
    ├── Assignment2_Report.docx
    ├── data/             # train/test SFT data, OOD set, dataset card
    ├── notebooks/        # 01_data_build, 02_train_eval, 03_experiments
    ├── outputs/          # eval + experiment results (json)
    ├── reports/          # figures, eval tables (png/csv/txt)
    └── src/              # config, data_utils, eval_utils, gen_utils, retrieval, sft_utils
```

## Assignment 1 — Continued pre-training with LoRA

Domain-adapts a Gemma-3 base checkpoint (`google/gemma-3-*-pt`) to the Sherlock
Holmes corpus using the autoregressive LM objective with LoRA adapters.

- **Data:** 9 Sherlock Holmes books from Project Gutenberg, cleaned and chunked
  (878 train / 60 val chunks at `max_length=1024`; validation book held out =
  *The Sign of the Four*).
- **Memory estimation:** analytical estimates of weights, optimizer, gradient and
  activation memory across model sizes and sequence lengths (see `reports/table*.csv`).
- **Ablations:** LoRA rank, target modules, learning rate, scheduler, epochs,
  chunking strategy, model size (1B/4B/12B), and 4-bit QLoRA — summarized in
  `outputs/ablations/` and `reports/ablation_*`.

## Assignment 2 — Supervised fine-tuning (SFT)

Instruction-tunes the Part 1 LoRA model into a Sherlock Holmes QA assistant.

- **Data:** combined provided + Gemini-generated, passage-grounded QA pairs
  (803 rows → 695 train / 108 closed held-out test). See `data/DATASET_CARD.md`.
- **Training:** SFT in OpenAI `messages` format; response-only vs full-sequence
  loss comparison.
- **Experiments:** LoRA rank sweep, target-module choice, data-scale curve,
  retrieval grounding, few-shot prompting, and catastrophic-forgetting checks
  (`outputs/experiments/`, `reports/`).

## Notes

The following are intentionally **excluded** from version control (see `.gitignore`)
because they are large and/or regenerable from the notebooks:

- `wandb/` experiment logs
- HuggingFace `*.arrow` dataset caches and `*.pkl` cleaned corpus
- model weights / LoRA adapters (`Model/`, `*.safetensors`, …)

Run the `notebooks/` in order to regenerate processed data and trained adapters.
