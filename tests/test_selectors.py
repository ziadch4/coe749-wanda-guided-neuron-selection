import torch

from wgns.config import n_remove
from wgns.selectors import count_key, kept_indices, rownorm_key, select_removed
from wgns.toy_check import run_toy_check


def test_toy_example():
    run_toy_check(verbose=False)


def test_n_remove_floor():
    assert n_remove(0.2, 4864) == 972
    assert n_remove(0.3, 8192) == 2457
    assert n_remove(0.3, 10) == 3          # float error guard
    assert n_remove(0.5, 4864) == 2432


def test_count_total_marks():
    S = torch.rand(17, 50)
    for q in (0.2, 0.3, 0.5):
        c = count_key(S, q)
        assert c.sum().item() == 17 * n_remove(q, 50)


def test_rownorm_skips_zero_rows():
    S = torch.rand(5, 8)
    S[2] = 0
    key = rownorm_key(S)
    assert torch.isfinite(key).all()
    assert torch.allclose(key.sum(), torch.tensor(4.0), atol=1e-5)  # 4 non-zero rows


def test_rownorm_invariant_to_row_scale():
    S = torch.rand(6, 10)
    S2 = S.clone()
    S2[3] *= 100
    r1, _ = select_removed("rownorm", S, 0.3)
    r2, _ = select_removed("rownorm", S2, 0.3)
    assert torch.equal(r1, r2)


def test_kept_is_complement_ascending():
    removed = torch.tensor([7, 1, 4])
    kept = kept_indices(9, torch.sort(removed).values)
    assert kept.tolist() == [0, 2, 3, 5, 6, 8]


def test_count_ties_lower_index_first():
    S = torch.eye(4)                  # each row marks all three off-diagonal zeros
    removed, key = select_removed("count", S, r=0.5, q=0.75)
    assert key.tolist() == [3, 3, 3, 3]
    assert removed.tolist() == [0, 1]


def test_per_row_ties_mark_lower_indices():
    S = torch.ones(2, 4)
    assert count_key(S, q=0.5).tolist() == [2, 2, 0, 0]
