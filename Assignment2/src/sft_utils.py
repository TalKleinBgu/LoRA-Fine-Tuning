"""
SFT training helpers for Part 2.

Key requirement from the assignment: MERGE the Part 1 LoRA adapter into the base
weights first, then train a FRESH LoRA adapter on top. We never retrain Part 1's
adapter. gemma-3-4b fits in bf16 on a 48 GB card, so we merge & train in bf16
(QLoRA stays available via load_4bit for the memory-constrained fallback).
"""
from __future__ import annotations
import gc
import math
import json
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, LoraConfig
from trl import SFTConfig, SFTTrainer

from . import config
from .data_utils import install_chat_template


def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(config.MODEL_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    install_chat_template(tok)
    return tok


def load_base(load_4bit: bool = False):
    """Load the raw gemma-3-4b-pt base model (no Part 1 adapter)."""
    quant = None
    if load_4bit:
        from transformers import BitsAndBytesConfig
        quant = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4")
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_ID, dtype=torch.bfloat16,
        attn_implementation="eager",        # Gemma-3 recommends eager attention
        quantization_config=quant, device_map="auto")
    return model


def load_part1_merged():
    """Load base + Part 1 LoRA adapter, then merge into bf16 weights.

    Returns a plain (non-PEFT) model ready to receive a fresh adapter. We do NOT
    merge into a 4-bit model (unsupported / lossy) — merge happens in bf16.
    """
    base = load_base(load_4bit=False)
    peft = PeftModel.from_pretrained(base, str(config.PART1_ADAPTER))
    merged = peft.merge_and_unload()
    return merged


def attach_saved_adapter(merged_model, adapter_dir: str | Path):
    """Load a previously-saved fresh LoRA adapter on top of a merged model
    (used for evaluation / experiments after training)."""
    return PeftModel.from_pretrained(merged_model, str(adapter_dir))


def make_lora_config(rank: int = 16, alpha: int | None = None,
                     target_attention: bool = True, target_mlp: bool = True,
                     dropout: float = 0.05) -> LoraConfig:
    if alpha is None:
        alpha = rank
    targets = []
    if target_attention:
        targets += ["q_proj", "k_proj", "v_proj", "o_proj"]
    if target_mlp:
        targets += ["gate_proj", "up_proj", "down_proj"]
    return LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=dropout,
                      bias="none", task_type="CAUSAL_LM", target_modules=targets)


def run_sft(model, tokenizer, train_recs: list[dict], output_dir: str | Path,
            peft_config: LoraConfig, *,
            response_only_loss: bool = True,
            learning_rate: float = 2e-4, num_train_epochs: float = 3.0,
            per_device_train_batch_size: int = 1, gradient_accumulation_steps: int = 8,
            warmup_ratio: float = 0.03, lr_scheduler_type: str = "cosine",
            optim: str = "paged_adamw_8bit", max_length: int = config.MAX_LENGTH,
            logging_steps: int = 5, seed: int = config.SEED,
            report_to: str = "none", run_name: str | None = None,
            save_adapter: bool = False) -> dict:
    """Train a fresh LoRA adapter via TRL SFTTrainer on conversational data.

    `response_only_loss=True` masks the loss to assistant tokens only (uses the
    {% generation %} tags in our chat template). False => loss over the full
    sequence (instruction + answer) for the loss-mask ablation.
    """
    train_ds = Dataset.from_list([{"messages": r["messages"]} for r in train_recs])

    args = SFTConfig(
        output_dir=str(output_dir),
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate, warmup_ratio=warmup_ratio,
        lr_scheduler_type=lr_scheduler_type, optim=optim,
        bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=max_length, packing=False,
        assistant_only_loss=response_only_loss,
        logging_steps=logging_steps, save_strategy="no",
        report_to=report_to, run_name=run_name, seed=seed,
    )
    trainer = SFTTrainer(model=model, args=args, train_dataset=train_ds,
                         peft_config=peft_config, processing_class=tokenizer)
    result = trainer.train()

    # capture the loss curve from the trainer log history
    loss_curve = [(h.get("step"), h.get("loss"))
                  for h in trainer.state.log_history if "loss" in h]
    if save_adapter:
        trainer.model.save_pretrained(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))
    return {
        "train_loss": result.metrics.get("train_loss"),
        "train_runtime": result.metrics.get("train_runtime"),
        "loss_curve": loss_curve,
        "trainer": trainer,
        "model": trainer.model,
    }


def cleanup(*objs):
    """Free VRAM between runs (mirrors Part 1's per-run cleanup)."""
    for o in objs:
        try:
            del o
        except Exception:
            pass
    gc.collect()
    torch.cuda.empty_cache()


def save_results(results: dict, path: str | Path):
    clean = {k: v for k, v in results.items() if k not in ("trainer", "model")}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(clean, indent=2, default=str))
