"""Choose neurons per layer and physically remove them from the MLPs.

A "plan" is a plain dict saved to disk:
    {"selector", "r", "q", "width_before", "width_after",
     "kept": {layer: LongTensor}, "removed": {layer: LongTensor},
     "layer_stats": {layer: {...}}}
Rebuilding a pruned model needs only the dense checkpoint and this plan.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .activations import collect_down_proj_norms
from .config import atomic_torch_save, n_remove
from .diagnostics import lost_high_scores
from .model_io import mlp_blocks
from .selectors import kept_indices, score_matrix, select_removed


# ---- choosing neurons -------------------------------------------------------------

def plan_layer(down_weight: torch.Tensor, norm: torch.Tensor, selector: str,
               r: float, q: float | None):
    """Selection for one layer. Returns (kept, removed, stats)."""
    m = down_weight.shape[1]
    S = score_matrix(down_weight, norm)
    removed, key = select_removed(selector, S, r, q)
    kept = kept_indices(m, removed)
    stats = lost_high_scores(S, removed)
    if selector == "count":
        stats["marks_on_removed_frac"] = (key[removed].sum() / key.sum().clamp_min(1)).item()
    del S
    return kept, removed.cpu(), stats


def make_plan(model, norms: dict, selector: str, r: float, q: float | None = None) -> dict:
    """Plan for every layer from precomputed (dense) norms, one layer at a time."""
    blocks = mlp_blocks(model)
    m = blocks[0].down_proj.in_features
    plan = {"selector": selector, "r": r, "q": q, "kept": {}, "removed": {},
            "layer_stats": {}, "calib_mode": "dense", "width_before": m}
    for l, b in enumerate(blocks):
        kept, removed, stats = plan_layer(b.down_proj.weight, norms[l], selector, r, q)
        plan["kept"][l], plan["removed"][l], plan["layer_stats"][l] = kept, removed, stats
    widths = {len(k) for k in plan["kept"].values()}
    assert widths == {m - n_remove(r, m)}, f"unexpected per-layer widths: {widths}"
    plan["width_after"] = m - n_remove(r, m)
    return plan


# ---- physical removal -----------------------------------------------------------------

def _slice_linear(lin: nn.Linear, idx: torch.Tensor, dim: int) -> nn.Linear:
    """New Linear keeping rows (dim=0) or columns (dim=1) `idx` of the weight."""
    W = lin.weight.data
    idx = idx.to(W.device)
    W_new = W.index_select(dim, idx).clone()
    out_f, in_f = W_new.shape
    has_bias = lin.bias is not None
    new = nn.Linear(in_f, out_f, bias=has_bias, device=W.device, dtype=W.dtype)
    new.weight.data.copy_(W_new)
    if has_bias:
        b = lin.bias.data
        new.bias.data.copy_(b.index_select(0, idx) if dim == 0 else b)
    return new


def prune_block(block, kept: torch.Tensor) -> None:
    """Keep neurons `kept` (ascending) in one MLP: gate/up rows, down columns."""
    block.gate_proj = _slice_linear(block.gate_proj, kept, dim=0)
    block.up_proj = _slice_linear(block.up_proj, kept, dim=0)
    block.down_proj = _slice_linear(block.down_proj, kept, dim=1)
    if hasattr(block, "intermediate_size"):
        block.intermediate_size = len(kept)


def apply_plan(model, plan: dict) -> None:
    """Prune every layer in place and update config.intermediate_size."""
    blocks = mlp_blocks(model)
    for l, b in enumerate(blocks):
        prune_block(b, plan["kept"][l])
    widths = {b.down_proj.in_features for b in blocks}
    assert widths == {plan["width_after"]}, f"unexpected widths after pruning: {widths}"
    model.config.intermediate_size = plan["width_after"]


# ---- progressive calibration (robustness check) ---------------------------------------

def make_and_apply_progressive(model, input_ids, selector: str, r: float,
                               q: float | None = None, verbose: bool = True) -> dict:
    """Layer by layer: collect norms on the partly pruned model, select, prune.

    Layer l's activations come from a model whose layers < l are already pruned.
    """
    blocks = mlp_blocks(model)
    m = blocks[0].down_proj.in_features
    plan = {"selector": selector, "r": r, "q": q, "kept": {}, "removed": {},
            "layer_stats": {}, "calib_mode": "progressive", "width_before": m}
    for l, b in enumerate(blocks):
        norm = collect_down_proj_norms(model, input_ids, layers=[l], verbose=False)[l]
        kept, removed, stats = plan_layer(b.down_proj.weight, norm, selector, r, q)
        prune_block(b, kept)
        plan["kept"][l], plan["removed"][l], plan["layer_stats"][l] = kept, removed, stats
        if verbose:
            print(f"  progressive: layer {l} pruned to {len(kept)}")
    plan["width_after"] = m - n_remove(r, m)
    model.config.intermediate_size = plan["width_after"]
    return plan


# ---- save / load -----------------------------------------------------------------------

def save_plan(plan: dict, run_dir) -> Path:
    p = Path(run_dir) / "plan.pt"
    p.parent.mkdir(parents=True, exist_ok=True)
    atomic_torch_save(p, plan)
    return p


def load_plan(run_dir) -> dict:
    return torch.load(Path(run_dir) / "plan.pt")


def save_pruned_checkpoint(model, tok, path) -> None:
    path = Path(path)
    model.save_pretrained(path, safe_serialization=True)
    tok.save_pretrained(path)
