"""Diagnostics for the report: lost high-scoring connections and cross-draw overlap."""
from __future__ import annotations

import torch


def lost_high_scores(S: torch.Tensor, removed: torch.Tensor,
                     top_fracs=(0.001, 0.01)) -> dict:
    """How many of the layer's highest-scoring connections sit in removed columns.

    Large scores are reported as candidates only; they are not called
    'super weights' unless that is established for the checkpoint.
    """
    d_out, m = S.shape
    flat = S.reshape(-1)
    col_removed = torch.zeros(m, dtype=torch.bool, device=S.device)
    col_removed[removed.to(S.device)] = True
    out = {"max_score": flat.max().item()}
    removed_scores = S[:, col_removed]
    out["max_lost_score"] = removed_scores.max().item() if removed_scores.numel() else 0.0
    out["lost_score_mass"] = (removed_scores.sum() / flat.sum()).item() if flat.sum() > 0 else 0.0
    for f in top_fracs:
        k = max(1, int(f * flat.numel()))
        top = torch.topk(flat, k).indices
        cols = top % m
        out[f"lost_top{f:g}"] = col_removed[cols].float().mean().item()
    return out


def layer_stats_table(plan: dict):
    """Per-layer lost-score diagnostics from a saved plan, as a DataFrame."""
    import pandas as pd

    df = pd.DataFrame.from_dict(plan["layer_stats"], orient="index")
    df.index.name = "layer"
    df.insert(0, "selector", plan["selector"])
    df.insert(1, "r", plan["r"])
    return df


def removed_overlap(removed_a: dict, removed_b: dict) -> dict:
    """Per-layer overlap of removed neuron ids between two draws.

    Returns {layer: {"jaccard": .., "shared_frac": ..}}; shared_frac is
    |A & B| / |A| (both sets have the same size at equal r).
    """
    out = {}
    for l in removed_a:
        a = set(removed_a[l].tolist())
        b = set(removed_b[l].tolist())
        inter = len(a & b)
        union = len(a | b)
        out[l] = {"jaccard": inter / union if union else 1.0,
                  "shared_frac": inter / len(a) if a else 1.0}
    return out


def summarize_overlap(overlap: dict) -> dict:
    j = [v["jaccard"] for v in overlap.values()]
    s = [v["shared_frac"] for v in overlap.values()]
    return {"mean_jaccard": sum(j) / len(j), "min_jaccard": min(j),
            "mean_shared_frac": sum(s) / len(s), "min_shared_frac": min(s)}
