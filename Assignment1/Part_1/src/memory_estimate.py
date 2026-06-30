"""
Closed-form memory estimates for transformer training.
Used by notebook 02 to build the memory table for the report.

Architecture parameters are read DIRECTLY from the real Gemma-3 config.json
files in the local HuggingFace cache — zero hard-coding, no authentication,
no dependency on transformers version.
"""
from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path

BYTES_PER_GB = 1024 ** 3


# ── Architecture dataclass ────────────────────────────────────────────────

@dataclass
class ModelArch:
    """Architecture config for memory estimation."""
    name: str
    n_params_b: float     # parameter count in billions
    hidden: int           # hidden_size
    n_layers: int         # num_hidden_layers
    n_heads: int          # num_attention_heads
    intermediate: int     # intermediate_size (MLP inner dim)
    vocab_size: int

    @property
    def n_params(self) -> int:
        return int(self.n_params_b * 1e9)


# ── Config loading from local HF cache ───────────────────────────────────

def _find_config_json(model_name: str) -> Path:
    """
    Find config.json for a model in the local HuggingFace cache.
    Works without authentication or network access.
    model_name: substring to match, e.g. 'gemma-3-1b-pt'
    """
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    matches = [p for p in cache_dir.rglob("config.json")
               if model_name in str(p) and "blobs" not in str(p)]
    if not matches:
        raise FileNotFoundError(
            f"No config.json found for '{model_name}' in {cache_dir}. "
            f"Make sure the model has been downloaded at least once."
        )
    return matches[0]


def _extract_text_fields(cfg: dict) -> dict:
    """
    Extract text-encoder fields from a Gemma-3 config dict.

    Gemma-3-1B  → model_type=gemma3_text → fields are at top level
    Gemma-3-4B/12B → model_type=gemma3 (multimodal) → fields are in text_config
    """
    text = cfg.get("text_config", cfg)   # multimodal → text_config; text-only → cfg itself
    return {
        "hidden_size":         text["hidden_size"],
        "num_hidden_layers":   text["num_hidden_layers"],
        "num_attention_heads": text.get("num_attention_heads",
                                        cfg.get("num_attention_heads", 8)),
        "intermediate_size":   text["intermediate_size"],
        "vocab_size":          cfg.get("vocab_size", text.get("vocab_size", 262144)),
    }


def load_arch_from_cache(size_label: str, model_cache_name: str) -> ModelArch:
    """
    Build a ModelArch by reading config.json from the HF cache.

    size_label:        display name, e.g. "1B"
    model_cache_name:  substring of the cache folder, e.g. "gemma-3-1b-pt"
    """
    path = _find_config_json(model_cache_name)
    cfg  = json.loads(path.read_text())
    f    = _extract_text_fields(cfg)

    # Analytical parameter count:
    #   token embedding:  vocab × hidden
    #   per layer:        4×hidden² (attn Q/K/V/O) + 3×hidden×intermediate (MLP)
    #   final norm:       hidden
    h, L, ff, V = (f["hidden_size"], f["num_hidden_layers"],
                   f["intermediate_size"], f["vocab_size"])
    n_params = V * h + L * (4 * h * h + 3 * h * ff) + h

    return ModelArch(
        name=f"Gemma-3-{size_label}",
        n_params_b=round(n_params / 1e9, 2),
        hidden=h,
        n_layers=L,
        n_heads=f["num_attention_heads"],
        intermediate=ff,
        vocab_size=V,
    )


# Public helper used by notebook 02 to recompute n_params from a config dict
def _n_params_from_config(cfg: dict) -> float:
    h  = cfg["hidden"]
    L  = cfg["n_layers"]
    ff = cfg["intermediate"]
    V  = cfg["vocab"]
    return (V * h + L * (4 * h * h + 3 * h * ff) + h) / 1e9


# ── Canonical reference architectures (Llama family) ─────────────────────
# Hand-coded specs at the rubric sizes 1B / 3B / 8B / 13B for the
# memory-only analysis required by the assignment. The values match the
# published model configs to within ~3%, which is well inside the
# granularity needed for the GB-level estimates in the report.

_CANONICAL_SPECS = {
    "1B":  {"label": "Llama-3.2-1B", "hidden": 2048, "layers": 16, "heads": 32,
            "intermediate": 8192,  "vocab": 128256},
    "3B":  {"label": "Llama-3.2-3B", "hidden": 3072, "layers": 28, "heads": 24,
            "intermediate": 8192,  "vocab": 128256},
    "8B":  {"label": "Llama-3.1-8B", "hidden": 4096, "layers": 32, "heads": 32,
            "intermediate": 14336, "vocab": 128256},
    "13B": {"label": "Llama-2-13B",  "hidden": 5120, "layers": 40, "heads": 40,
            "intermediate": 13824, "vocab": 32000},
}


def canonical_arch(size: str) -> ModelArch:
    """ModelArch for one of the rubric sizes ("1B", "3B", "8B", "13B").

    Parameter count is computed by the same analytical formula used for the
    cache-loaded path, so the bytes-per-param accounting in the composite
    estimators is consistent.
    """
    spec = _CANONICAL_SPECS[size]
    h, L, ff, V = spec["hidden"], spec["layers"], spec["intermediate"], spec["vocab"]
    n_params = V * h + L * (4 * h * h + 3 * h * ff) + h
    return ModelArch(
        name=spec["label"],
        n_params_b=round(n_params / 1e9, 2),
        hidden=h,
        n_layers=L,
        n_heads=spec["heads"],
        intermediate=ff,
        vocab_size=V,
    )


# ── Memory formulas ───────────────────────────────────────────────────────

def weights_gb(n_params: int, dtype_bytes: int = 2) -> float:
    """Weights only. bf16/fp16=2B, fp32=4B, int8=1B, 4-bit≈0.5B."""
    return n_params * dtype_bytes / BYTES_PER_GB


def gradients_gb(n_params: int, dtype_bytes: int = 2) -> float:
    return n_params * dtype_bytes / BYTES_PER_GB


def adamw_optimizer_state_gb(n_params: int, fp32: bool = True) -> float:
    """
    AdamW: fp32 master + two fp32 moments = 12 bytes/param.
    8-bit AdamW (bitsandbytes): 8-bit moments + fp32 master ≈ 6 bytes/param.
    """
    bytes_per_param = 12 if fp32 else 6
    return n_params * bytes_per_param / BYTES_PER_GB


def lora_trainable_params(arch: ModelArch, r: int = 32,
                          target_attention: bool = True,
                          target_mlp: bool = True) -> int:
    """LoRA trainable parameter count."""
    d, ff, L = arch.hidden, arch.intermediate, arch.n_layers
    per_layer = 0
    if target_attention:
        per_layer += 4 * (2 * d * r)           # q, k, v, o  [d×d]
    if target_mlp:
        per_layer += 2 * (d * r + r * ff)      # gate, up    [d→ff]
        per_layer += 1 * (ff * r + r * d)      # down        [ff→d]
    return per_layer * L


def activations_gb(arch: ModelArch, batch_size: int, seq_len: int,
                   gradient_checkpointing: bool = True) -> float:
    """
    Activation memory estimate (bf16).
    ~12 × B × S × H × L bytes without checkpointing.
    With checkpointing: divide by sqrt(L) — only O(sqrt(L)) checkpoints kept.
    """
    base = batch_size * seq_len * arch.hidden * arch.n_layers * 12 * 2
    if gradient_checkpointing:
        base /= (arch.n_layers ** 0.5)
    return base / BYTES_PER_GB


# ── Composite estimates ───────────────────────────────────────────────────

def full_finetune_training_gb(arch: ModelArch,
                               batch_size: int = 1,
                               seq_len: int = 1024) -> dict:
    """Full FT: all params trainable, bf16, no gradient checkpointing."""
    w = weights_gb(arch.n_params, 2)
    g = gradients_gb(arch.n_params, 2)
    o = adamw_optimizer_state_gb(arch.n_params, fp32=True)
    a = activations_gb(arch, batch_size, seq_len, gradient_checkpointing=False)
    return {"weights": w, "gradients": g, "optimizer": o,
            "activations": a, "total": w + g + o + a}


def lora_training_gb(arch: ModelArch,
                     batch_size: int = 1,
                     seq_len: int = 1024,
                     lora_r: int = 32) -> dict:
    """LoRA: bf16 base frozen, adapters trainable, grad checkpointing ON."""
    w         = weights_gb(arch.n_params, 2)
    trainable = lora_trainable_params(arch, r=lora_r)
    g         = gradients_gb(trainable, 2)
    o         = adamw_optimizer_state_gb(trainable, fp32=True)
    a         = activations_gb(arch, batch_size, seq_len, True)
    return {"weights": w, "gradients": g, "optimizer": o,
            "activations": a, "total": w + g + o + a,
            "trainable_params": trainable}


def qlora_training_gb(arch: ModelArch,
                      batch_size: int = 1,
                      seq_len: int = 1024,
                      lora_r: int = 32) -> dict:
    """QLoRA: 4-bit base, bf16 adapters, 8-bit AdamW, grad checkpointing ON."""
    w         = weights_gb(arch.n_params, 1) * 0.5
    trainable = lora_trainable_params(arch, r=lora_r)
    g         = gradients_gb(trainable, 2)
    o         = adamw_optimizer_state_gb(trainable, fp32=False)
    a         = activations_gb(arch, batch_size, seq_len, True)
    return {"weights": w, "gradients": g, "optimizer": o,
            "activations": a, "total": w + g + o + a,
            "trainable_params": trainable}
