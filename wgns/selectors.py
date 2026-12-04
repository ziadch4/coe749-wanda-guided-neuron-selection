"""Neuron selectors. Pure tensor code, no model needed, so it runs on CPU tests.

Shapes follow the down_proj weight W: [d_out, m], where each column j is one
intermediate MLP neuron and each row i is one output (hidden) dimension.

Score of a connection:   s_ij = |W_ij| * a_j    (a_j = L2 norm of neuron j's input)

Ties are broken by ascending original neuron index everywhere: we always use a
stable sort, so among equal keys the lower index comes first.
"""
from __future__ import annotations

import torch

from .config import n_remove


def score_matrix(W: torch.Tensor, act_norm: torch.Tensor) -> torch.Tensor:
    """Wanda scores in FP32. W: [d_out, m], act_norm: [m] -> [d_out, m]."""
    assert W.dim() == 2 and act_norm.dim() == 1, "expected W [d_out, m] and a [m]"
    assert W.shape[1] == act_norm.shape[0], (
        f"width mismatch: W has {W.shape[1]} columns, norms have {act_norm.shape[0]}"
    )
    return W.detach().float().abs() * act_norm.float().to(W.device).unsqueeze(0)


# ---- per-neuron keys ---------------------------------------------------------

def wanda_sp_key(S: torch.Tensor) -> torch.Tensor:
    """Column sums. Smallest sums are removed."""
    return S.sum(dim=0)


def count_key(S: torch.Tensor, q: float) -> torch.Tensor:
    """Per output row, mark the floor(q*m) lowest scores; count marks per neuron.

    Highest counts are removed. Returns an int64 tensor of length m.
    """
    d_out, m = S.shape
    k = n_remove(q, m)
    if k == 0:
        return torch.zeros(m, dtype=torch.long, device=S.device)
    marked = torch.sort(S, dim=1, stable=True).indices[:, :k]
    counts = torch.bincount(marked.reshape(-1), minlength=m)
    assert counts.sum().item() == d_out * k, "total marks must equal d_out * floor(q*m)"
    return counts


def rownorm_key(S: torch.Tensor) -> torch.Tensor:
    """Divide each score by its row sum (zero-total rows skipped), then column sums.

    Smallest sums are removed.
    """
    row_sum = S.sum(dim=1, keepdim=True)
    valid = row_sum > 0
    S_norm = torch.where(valid, S / row_sum.clamp_min(torch.finfo(S.dtype).tiny), 0.0)
    return S_norm.sum(dim=0)


# ---- selection -----------------------------------------------------------------

def neuron_key(selector: str, S: torch.Tensor, q: float | None = None) -> torch.Tensor:
    if selector == "wanda_sp":
        return wanda_sp_key(S)
    if selector == "count":
        assert q is not None, "count selector needs q"
        return count_key(S, q)
    if selector == "rownorm":
        return rownorm_key(S)
    raise ValueError(f"unknown selector: {selector}")


def removal_order(selector: str, key: torch.Tensor) -> torch.Tensor:
    """Neuron indices in the order they would be removed (first = removed first)."""
    if selector == "count":
        # highest count first; stable sort on -count keeps lower index first on ties
        return torch.sort(-key, stable=True).indices
    return torch.sort(key, stable=True).indices  # smallest sum first


def select_removed(selector: str, S: torch.Tensor, r: float, q: float | None = None):
    """Return (removed indices sorted ascending, per-neuron key)."""
    m = S.shape[1]
    n = n_remove(r, m)
    key = neuron_key(selector, S, q)
    removed = removal_order(selector, key)[:n]
    return torch.sort(removed).values, key


def kept_indices(m: int, removed: torch.Tensor) -> torch.Tensor:
    """Complement of `removed` in [0, m), ascending order (original order kept)."""
    mask = torch.ones(m, dtype=torch.bool)
    mask[removed.cpu()] = False
    return torch.nonzero(mask, as_tuple=False).squeeze(1)
