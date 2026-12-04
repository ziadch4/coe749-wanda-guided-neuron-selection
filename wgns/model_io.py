"""Loading models/tokenizers and reaching their MLP blocks.

Works for Llama-style and Qwen2-style decoders, whose MLPs are
gate_proj [m, d], up_proj [m, d] and down_proj [d, m].
"""
from __future__ import annotations

import os

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def get_hf_token() -> str | None:
    """HF token from Kaggle Secrets (label HF_TOKEN) or the environment."""
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok
    try:
        from kaggle_secrets import UserSecretsClient

        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None


def _dtype_kwarg(dtype: torch.dtype) -> dict:
    # transformers >= 4.56 renamed torch_dtype -> dtype
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


def load_tokenizer(model_id: str, revision: str = "main"):
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision, token=get_hf_token())
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(model_id: str, revision: str = "main", dtype: str = "float16",
               device: str | None = None):
    """Load a causal LM in eval mode on one device."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        token=get_hf_token(),
        low_cpu_mem_usage=True,
        **_dtype_kwarg(_DTYPES[dtype]),
    )
    model.to(device)
    model.eval()
    model.config.use_cache = False
    return model


def model_device(model) -> torch.device:
    return next(model.parameters()).device


def decoder_layers(model):
    return model.model.layers


def mlp_blocks(model) -> list:
    blocks = [layer.mlp for layer in decoder_layers(model)]
    for i, b in enumerate(blocks):
        for name in ("gate_proj", "up_proj", "down_proj"):
            assert hasattr(b, name), f"layer {i} MLP has no {name}; unsupported architecture"
    return blocks


def mlp_widths(model) -> list[int]:
    return [b.down_proj.in_features for b in mlp_blocks(model)]


def mlp_param_count(model) -> int:
    total = 0
    for b in mlp_blocks(model):
        for lin in (b.gate_proj, b.up_proj, b.down_proj):
            total += lin.weight.numel() + (lin.bias.numel() if lin.bias is not None else 0)
    return total


def total_param_count(model) -> int:
    # counts tied embeddings once
    return sum(p.numel() for p in model.parameters())


def model_record(model, tok, revision: str) -> dict:
    """Facts about the checkpoint to store with every run."""
    cfg = model.config
    return {
        "model_id": cfg._name_or_path,
        "revision_requested": revision,
        "commit_hash": getattr(cfg, "_commit_hash", None),
        "tokenizer": tok.name_or_path,
        "tokenizer_class": type(tok).__name__,
        "vocab_size": len(tok),
        "n_layers": len(decoder_layers(model)),
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.intermediate_size,
        "mlp_bias": any(b.down_proj.bias is not None for b in mlp_blocks(model)),
        "total_params": total_param_count(model),
        "mlp_params": mlp_param_count(model),
        "dtype": str(next(model.parameters()).dtype),
    }
