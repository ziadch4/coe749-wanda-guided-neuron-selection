import json
import math
from dataclasses import replace

import pytest

import torch
import torch.nn.functional as F

import wgns.run as run_mod
from tests.tiny_models import TinyTok, tiny_model
from wgns.config import RunConfig
from wgns.eval_ppl import make_windows, perplexity
from wgns.eval_tasks import TASKS, extract_metrics, task_protocol
from wgns.results import results_table


def test_qwen3b_config_round_trip(tmp_path):
    """Archived 3B configs must resolve without a notebook mutating MODELS."""
    cfg = RunConfig(model_key="qwen3b", out_root=str(tmp_path))
    path = cfg.save(tmp_path / "qwen3b.json")
    restored = RunConfig.load(path)
    assert restored.model_id == "Qwen/Qwen2.5-3B"
    assert restored.run_name == cfg.run_name


def _stream(n=300, seed=3):
    return torch.randint(0, 128, (n,), generator=torch.Generator().manual_seed(seed))


def test_chunked_ppl_matches_naive():
    model = tiny_model()
    ids = _stream()
    out = perplexity(model, None, seqlen=64, ids=ids, verbose=False)
    windows = make_windows(ids, 64)
    assert out["windows"] == 4 and out["scored_tokens"] == 4 * 63   # tail of 44 dropped
    nll, n = 0.0, 0
    with torch.no_grad():
        for w in windows:
            logits = model(input_ids=w[None]).logits[0, :-1].float()
            nll += F.cross_entropy(logits, w[1:], reduction="sum").item()
            n += 63
    assert math.isclose(out["ppl"], math.exp(nll / n), rel_tol=1e-5)


def test_extract_metrics_mean():
    res = {"results": {t: {"acc,none": 0.5, "acc_norm,none": 0.6} for t in
                       ["boolq", "piqa", "hellaswag", "winogrande", "arc_easy",
                        "arc_challenge", "openbookqa"]}}
    m = extract_metrics(res)
    assert m["boolq"] == 0.5 and m["piqa"] == 0.6
    assert math.isclose(m["task_mean"], (2 * 0.5 + 5 * 0.6) / 7)


def test_run_condition_offline(tmp_path, monkeypatch):
    """Whole driver with the network parts replaced by tiny stand-ins."""
    calib = torch.randint(0, 128, (4, 32), generator=torch.Generator().manual_seed(0))
    stream = _stream(400)
    monkeypatch.setattr(run_mod, "load_dense", lambda cfg: (TinyTok(), tiny_model()))
    monkeypatch.setattr(run_mod, "get_calibration", lambda cfg, tok: (calib, {}))
    monkeypatch.setattr("wgns.eval_ppl.load_wikitext_ids", lambda tok, split: stream)

    rows = []
    for sel, r in [("dense", 0.0), ("count", 0.5), ("wanda_sp", 0.5), ("rownorm", 0.5)]:
        cfg = RunConfig(model_key="tiny", selector=sel, r=r, calib_nsamples=4, calib_seqlen=32,
                        eval_seqlen=64, out_root=str(tmp_path))
        rows.append(run_mod.run_condition(cfg, tasks=None))
    assert rows[0]["width"] == 40 and rows[1]["width"] == 20
    assert rows[1]["mlp_params"] == rows[0]["mlp_params"] // 2
    assert all(math.isfinite(r["ppl"]) for r in rows)

    # dense norms were saved once and reused
    assert len(list(tmp_path.glob("calib/*/down_proj_norms.pt"))) == 1
    # rerun reuses the saved plan and ppl
    cfg = RunConfig(model_key="tiny", selector="count", r=0.5, calib_nsamples=4,
                    calib_seqlen=32, eval_seqlen=64, out_root=str(tmp_path))
    again = run_mod.run_condition(cfg, tasks=None)
    assert again["ppl"] == rows[1]["ppl"]

    df = results_table(tmp_path)
    assert len(df) == 4
    saved = json.loads((tmp_path / "runs" / cfg.run_name / "config.json").read_text())
    assert saved["selector"] == "count"


def test_is_done(tmp_path):
    from wgns.results import append_row, is_done
    cfg = RunConfig(model_key="tiny", selector="count", r=0.3, eval_split="test", out_root=str(tmp_path))
    assert not is_done(cfg)
    assert results_table(tmp_path).empty
    protocol = task_protocol(TASKS, None, cfg.task_batch_size)
    complete = {"run_name": cfg.run_name, "ppl_split": "test", "eval_max_windows": None,
                "task_mean": 0.4, "scored_tokens": 7, "ppl": 2.0,
                "eval_protocol": protocol, **dict.fromkeys(TASKS, 0.4)}
    for change in [{"eval_max_windows": 5}, {"ppl": None}, {"openbookqa": None},
                   {"eval_protocol": dict(protocol, limit=100)}]:
        append_row(dict(complete, **change), tmp_path)
        assert not is_done(cfg)
    assert results_table(tmp_path, formal_only=True).empty
    append_row(complete, tmp_path)
    assert is_done(cfg)
    assert not is_done(replace(cfg, dtype="float32"))


def test_cache_identity_and_protocol(tmp_path):
    cfg = RunConfig(out_root=str(tmp_path), selector="count", r=0.2)
    assert cfg.calib_dir == replace(cfg, selector="wanda_sp", r=0.3).calib_dir
    for values in [{"revision": "abc"}, {"seed": 2}, {"dtype": "float32"}, {"calib_seqlen": 64}]:
        other = replace(cfg, **values)
        assert other.calib_dir != cfg.calib_dir and other.run_dir != cfg.run_dir
    for values in [{"eval_split": "test"}, {"eval_seqlen": 128}, {"eval_max_windows": 5}]:
        assert cfg.run_dir != replace(cfg, **values).run_dir


@pytest.mark.parametrize("result", [{"acc,none": 0.4}, {"acc_norm,none": float("nan")}])
def test_missing_or_invalid_declared_metric(result):
    with pytest.raises(ValueError):
        extract_metrics({"results": {"piqa": result}}, ["piqa"])


def test_tasks_resume_at_last_completed_task(tmp_path, monkeypatch):
    calls = []
    fail = True
    def harness(model, tok, tasks, batch_size, limit):
        task = tasks[0]
        calls.append((task, limit))
        if task == "piqa" and fail:
            raise RuntimeError("Simulated interruption")
        return {"results": {task: {"acc,none": 0.4, "acc_norm,none": 0.6}}}
    cfg = RunConfig(model_key="tiny", out_root=str(tmp_path))
    cfg.make_dirs()
    monkeypatch.setattr(run_mod, "run_lm_eval", harness)
    with pytest.raises(RuntimeError):
        run_mod.evaluate(cfg, None, None, run_ppl=False, tasks=["boolq", "piqa"])
    fail = False
    _, scores = run_mod.evaluate(cfg, None, None, run_ppl=False, tasks=["boolq", "piqa"])
    assert scores["task_mean"] == 0.5
    run_mod.evaluate(cfg, None, None, run_ppl=False, tasks=["piqa"], task_limit=10)
    assert calls == [("boolq", None), ("piqa", None), ("piqa", None), ("piqa", 10)]
