"""Slide 6-8 toy example: check both selectors before touching a model.

Expected (q = 1/3, m = 3, one neuron removed):
  counts (2, 1, 1), sums (3.1, 2.4, 2.3)
  count removes n1, Wanda-sp removes n3
  after multiplying row 2 by ten: counts unchanged, sums (4.0, 8.7, 7.7),
  Wanda-sp removes n1. The numbers below are copied from the submitted slides.
"""
from __future__ import annotations

import torch

from .selectors import count_key, select_removed, wanda_sp_key

TOY_SCORES = [
    [0.2, 0.9, 0.5],
    [0.1, 0.7, 0.6],
    [0.3, 0.2, 0.8],
    [2.5, 0.6, 0.4],
]


def run_toy_check(scores=TOY_SCORES, verbose: bool = True) -> None:
    S = torch.tensor(scores, dtype=torch.float32)
    q = 1 / 3
    r = 1 / 3  # floor(1/3 * 3) = 1 neuron removed

    counts = count_key(S, q)
    sums = wanda_sp_key(S)
    rem_count, _ = select_removed("count", S, r, q)
    rem_wanda, _ = select_removed("wanda_sp", S, r)

    assert counts.tolist() == [2, 1, 1], f"counts {counts.tolist()}"
    assert torch.allclose(sums, torch.tensor([3.1, 2.4, 2.3]), atol=1e-5), f"sums {sums.tolist()}"
    assert rem_count.tolist() == [0], f"count should remove n1, got {rem_count.tolist()}"
    assert rem_wanda.tolist() == [2], f"wanda_sp should remove n3, got {rem_wanda.tolist()}"

    # scale row 2 by ten
    S2 = S.clone()
    S2[1] *= 10
    counts2 = count_key(S2, q)
    rem_wanda2, sums2 = select_removed("wanda_sp", S2, r)
    assert torch.allclose(sums2, torch.tensor([4.0, 8.7, 7.7]), atol=1e-5), f"scaled sums {sums2.tolist()}"
    assert counts2.tolist() == counts.tolist(), "counts must not change when a row is scaled"
    assert rem_wanda2.tolist() == [0], f"wanda_sp should now remove n1, got {rem_wanda2.tolist()}"

    # tie rule: equal keys -> lower index removed first
    S_tie = torch.ones(2, 4)
    rem_tie, _ = select_removed("wanda_sp", S_tie, 0.5)
    assert rem_tie.tolist() == [0, 1], f"tie rule broken: {rem_tie.tolist()}"

    if verbose:
        print("counts        :", counts.tolist())
        print("wanda_sp sums :", [round(x, 4) for x in sums.tolist()])
        print("count removes : n%d" % (rem_count.item() + 1))
        print("wanda removes : n%d" % (rem_wanda.item() + 1))
        print("row 2 x10     : counts", counts2.tolist(), "| wanda removes n%d" % (rem_wanda2.item() + 1))
        print("scaled sums   :", [round(x, 4) for x in sums2.tolist()])
        print("Toy check passed.")


if __name__ == "__main__":
    run_toy_check()
