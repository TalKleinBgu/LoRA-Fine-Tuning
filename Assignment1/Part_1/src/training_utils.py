"""
Training helpers — kept thin so each notebook stays focused on a single concern.
"""
from __future__ import annotations
import math
import json
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer


def load_model_and_tokenizer(model_id: str, use_4bit: bool = False,
                              attn_impl: str = "sdpa"):
    """Load a causal LM, optionally with 4-bit quantization (QLoRA-style).

    attn_impl: 'sdpa' is safe everywhere; pass 'eager' for very small models
    where SDPA emits unsupported-kernel warnings.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_cfg = None
    if use_4bit:
        quant_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,          # torch_dtype deprecated → dtype
        attn_implementation=attn_impl,
        quantization_config=quant_cfg,
        device_map="auto",
    )
    if use_4bit:
        model = prepare_model_for_kbit_training(model)
    return model, tokenizer


def make_lora_config(rank: int = 32, alpha: int | None = None,
                     target_attention: bool = True,
                     target_mlp: bool = True) -> LoraConfig:
    """Build a LoRA config. alpha defaults to rank (scaling factor = 1)."""
    if alpha is None:
        alpha = rank
    targets = []
    if target_attention:
        targets += ["q_proj", "k_proj", "v_proj", "o_proj"]
    if target_mlp:
        targets += ["gate_proj", "up_proj", "down_proj"]
    return LoraConfig(
        r=rank,
        lora_alpha=alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
    )


def run_training(
    model,
    tokenizer,
    train_ds: Dataset,
    eval_ds: Dataset,
    output_dir: str | Path,
    peft_config: LoraConfig,
    *,
    # ── Optimization ──────────────────────────────────────────────────────────
    learning_rate: float = 2e-4,
    num_train_epochs: float = 1.0,
    per_device_train_batch_size: int = 1,       # 12B → batch=1 to stay safe
    gradient_accumulation_steps: int = 8,       # effective batch = 8
    warmup_ratio: float = 0.03,
    lr_scheduler_type: str = "cosine",
    optim: str = "paged_adamw_8bit",            # cuts optimizer memory ~2×
    # ── Data ──────────────────────────────────────────────────────────────────
    max_length: int = 1024,
    # ── Logging / eval ────────────────────────────────────────────────────────
    eval_steps: int = 50,
    logging_steps: int = 10,
    seed: int = 42,
    report_to: str = "none",
    run_name: str | None = None,            # for W&B / TensorBoard separation
) -> dict:
    """
    Train and return a dict of metrics. Lightweight wrapper around SFTTrainer
    so each ablation notebook stays at ~20 lines.
    """
    args = SFTConfig(
        output_dir=str(output_dir),
        # batch / accum
        per_device_train_batch_size=per_device_train_batch_size,
        per_device_eval_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        # schedule
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        lr_scheduler_type=lr_scheduler_type,
        optim=optim,
        # memory
        bf16=True,
        gradient_checkpointing=True,            # saves ~30% VRAM on activations
        # data
        max_length=max_length,
        dataset_text_field="text",
        packing=False,                          # already pre-chunked
        # logging
        logging_steps=logging_steps,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="no",                     # ablations don't need checkpoints
        report_to=report_to,
        run_name=run_name,                      # appears as run label in W&B
        seed=seed,
    )

    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        peft_config=peft_config,
        processing_class=tokenizer,
    )

    train_result = trainer.train()
    eval_result  = trainer.evaluate()

    return {
        "train_loss":      train_result.metrics.get("train_loss"),
        "train_runtime":   train_result.metrics.get("train_runtime"),
        "eval_loss":       eval_result.get("eval_loss"),
        "eval_perplexity": math.exp(eval_result["eval_loss"]) if "eval_loss" in eval_result else None,
        "trainer":         trainer,
    }


@torch.no_grad()
def compute_perplexity(model, tokenizer, texts: list[str],
                       max_length: int = 1024) -> float:
    """
    Token-level NLL with a non-overlapping sliding window, then exponentiated.
    This is the standard perplexity used in the assignment.
    """
    model.eval()
    device = next(model.parameters()).device   # works with device_map="auto"
    total_nll    = 0.0
    total_tokens = 0

    for text in texts:
        enc       = tokenizer(text, return_tensors="pt", truncation=False)
        input_ids = enc.input_ids.to(device)

        for i in range(0, input_ids.size(1), max_length):
            window = input_ids[:, i : i + max_length]
            if window.size(1) < 2:
                continue
            out     = model(window, labels=window)
            n_pred  = window.size(1) - 1
            total_nll    += out.loss.item() * n_pred
            total_tokens += n_pred

    return math.exp(total_nll / total_tokens)


def save_results(results: dict, path: str | Path):
    """Save a clean JSON of ablation results (strips non-serializable bits)."""
    clean = {k: v for k, v in results.items() if k != "trainer"}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(clean, indent=2, default=str))