"""Activation norms at the input of each down_proj (i.e. after gating).

For neuron j in layer l:   a_j = sqrt( sum over valid tokens of x_j^2 )
Sums are kept in FP32 even when the model runs in FP16.
"""
from __future__ import annotations

from pathlib import Path

import torch

from .config import atomic_torch_save
from .model_io import mlp_blocks, model_device


class _StopForward(Exception):
    """Raised inside a hook to skip the rest of the forward pass."""


@torch.no_grad()
def collect_down_proj_norms(model, input_ids: torch.Tensor, attention_mask=None,
                            layers: list[int] | None = None, batch_size: int = 1,
                            verbose: bool = True) -> dict[int, torch.Tensor]:
    """Return {layer index: FP32 norm vector [m]} on CPU.

    `layers` limits which layers are hooked. When given, the forward pass stops
    right after the last requested layer, which saves time for progressive runs.
    """
    blocks = mlp_blocks(model)
    layers = list(range(len(blocks))) if layers is None else sorted(layers)
    last = layers[-1]
    stop_early = last < len(blocks) - 1
    dev = model_device(model)
    sumsq = {l: torch.zeros(blocks[l].down_proj.in_features, dtype=torch.float32, device=dev)
             for l in layers}
    ntok = {"n": 0}
    cur_mask = {"m": None}

    def make_hook(l):
        def hook(module, inputs):
            x = inputs[0]                      # [B, T, m]
            m = cur_mask["m"]
            x = x[m] if m is not None else x.reshape(-1, x.shape[-1])
            sumsq[l].add_(x.float().pow(2).sum(dim=0))
            if stop_early and l == last:
                raise _StopForward
        return hook

    handles = [blocks[l].down_proj.register_forward_pre_hook(make_hook(l)) for l in layers]
    try:
        n = input_ids.shape[0]
        for start in range(0, n, batch_size):
            ids = input_ids[start: start + batch_size].to(dev)
            mask = None if attention_mask is None else attention_mask[start: start + batch_size].to(dev)
            cur_mask["m"] = None if mask is None else mask.bool()
            ntok["n"] += int(mask.sum()) if mask is not None else ids.numel()
            try:
                # call the decoder only; no lm_head logits needed
                model.model(input_ids=ids, attention_mask=mask, use_cache=False)
            except _StopForward:
                pass
            if verbose and (start // batch_size) % 16 == 0:
                print(f"  calibration batch {start // batch_size + 1}/{(n + batch_size - 1) // batch_size}")
    finally:
        for h in handles:
            h.remove()

    norms = {l: sumsq[l].sqrt().cpu() for l in layers}
    for l, v in norms.items():
        assert torch.isfinite(v).all(), f"non-finite activation norm in layer {l}"
    if verbose:
        print(f"Collected norms for {len(layers)} layers over {ntok['n']} tokens")
    return norms


def norms_path(cfg) -> Path:
    return Path(cfg.calib_dir) / "down_proj_norms.pt"


def get_dense_norms(cfg, model, input_ids) -> dict[int, torch.Tensor]:
    """Load saved dense norms for this (model, draw) or compute and save them once."""
    p = norms_path(cfg)
    if p.exists():
        print(f"Loaded dense activation norms from {p}")
        return torch.load(p)["norms"]
    norms = collect_down_proj_norms(model, input_ids)
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(p, {"norms": norms, "n_samples": int(input_ids.shape[0]),
                          "seqlen": int(input_ids.shape[1])})
    print(f"Saved dense activation norms to {p}")
    return norms
