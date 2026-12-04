import pytest
import torch

from tests.tiny_models import TinyTok, tiny_model
from wgns.activations import collect_down_proj_norms
from wgns.pruning import apply_plan, make_and_apply_progressive, make_plan
from wgns.verify import run_checks


def _ids(n=2, t=24, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 128, (n, t), generator=g)


@pytest.mark.parametrize("kind", ["llama", "qwen"])
@pytest.mark.parametrize("selector", ["wanda_sp", "count", "rownorm"])
def test_three_checks(tmp_path, kind, selector):
    model = tiny_model(kind)
    ids = _ids()
    norms = collect_down_proj_norms(model, ids, verbose=False)
    rep = run_checks(model, TinyTok(), norms, selector, 0.3, 0.3, ids, tmp_path / "ck", tol=1e-4)
    assert rep["all_passed"], rep


def test_norms_respect_attention_mask():
    model = tiny_model()
    ids = _ids(1, 10)
    full = collect_down_proj_norms(model, ids, verbose=False)
    mask = torch.ones_like(ids)
    mask[:, 5:] = 0
    # right-padding: the first 5 tokens are causally unaffected by the padded ones
    masked = collect_down_proj_norms(model, ids, attention_mask=mask, verbose=False)
    short = collect_down_proj_norms(model, ids[:, :5], verbose=False)
    assert torch.allclose(masked[0], short[0], atol=1e-5)
    assert not torch.allclose(masked[0], full[0])


def test_progressive_layer_widths():
    model = tiny_model(layers=3)
    plan = make_and_apply_progressive(model, _ids(), "count", 0.5, 0.5, verbose=False)
    assert model.config.intermediate_size == 20
    assert all(len(k) == 20 for k in plan["kept"].values())


def test_same_selection_on_repeat():
    model = tiny_model()
    norms = collect_down_proj_norms(model, _ids(), verbose=False)
    a = make_plan(model, norms, "wanda_sp", 0.3)
    b = make_plan(model, norms, "wanda_sp", 0.3)
    for l in a["kept"]:
        assert torch.equal(a["kept"][l], b["kept"][l])
    apply_plan(model, a)
    assert model.config.intermediate_size == 40 - 12


def test_single_layer_check():
    from wgns.verify import single_layer_check
    model = tiny_model("qwen")
    ids = _ids()
    norms = collect_down_proj_norms(model, ids, verbose=False)
    rep = single_layer_check(model, 1, norms[1], "count", 0.2, 0.2, ids, tol=1e-4)
    assert rep["passed"] and rep["survivors_exact"] and rep["n_removed"] == 8
    assert rep["shapes"]["down_proj"] == (32, 32)


def test_overlap_and_stats():
    from wgns.diagnostics import layer_stats_table, removed_overlap, summarize_overlap
    model = tiny_model()
    a = make_plan(model, collect_down_proj_norms(model, _ids(seed=1), verbose=False), "count", 0.3, 0.3)
    b = make_plan(model, collect_down_proj_norms(model, _ids(seed=2), verbose=False), "count", 0.3, 0.3)
    s = summarize_overlap(removed_overlap(a["removed"], b["removed"]))
    assert 0.0 <= s["mean_jaccard"] <= 1.0
    self_s = summarize_overlap(removed_overlap(a["removed"], a["removed"]))
    assert self_s["min_jaccard"] == 1.0
    df = layer_stats_table(a)
    assert len(df) == 3 and "lost_top0.01" in df.columns
