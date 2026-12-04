"""Run one condition end to end, with every stage cached under run_dir.

If a Kaggle session dies, rerunning the same config skips what is already
saved: the plan (kept indices), perplexity JSON and harness JSON.
"""
from __future__ import annotations

import gc
import json
import time
from dataclasses import replace
from pathlib import Path

import torch

from .activations import get_dense_norms
from .calib_data import get_calibration
from .config import RunConfig, atomic_json, environment_info, fingerprint, set_seed
from .eval_ppl import perplexity
from .eval_tasks import TASKS, extract_metrics, run_lm_eval, task_protocol
from .model_io import load_model, load_tokenizer, model_record
from .pruning import (apply_plan, load_plan, make_and_apply_progressive, make_plan,
                      save_plan, save_pruned_checkpoint)
from .results import append_row, make_row


def load_dense(cfg: RunConfig):
    tok = load_tokenizer(cfg.model_id, cfg.revision)
    model = load_model(cfg.model_id, cfg.revision, cfg.dtype)
    return tok, model


def build_pruned(cfg: RunConfig, model, tok) -> dict:
    """Prune `model` in place for cfg. Reuses a saved plan when one exists."""
    plan_file = Path(cfg.run_dir) / "plan.pt"
    if plan_file.exists():
        plan = load_plan(cfg.run_dir)
        print(f"Reusing saved plan from {plan_file}")
        apply_plan(model, plan)
        return plan
    input_ids, _ = get_calibration(cfg, tok)
    if cfg.calib_mode == "dense":
        norms = get_dense_norms(cfg, model, input_ids)
        plan = make_plan(model, norms, cfg.selector, cfg.r, cfg.q_eff)
        apply_plan(model, plan)
    else:
        plan = make_and_apply_progressive(model, input_ids, cfg.selector, cfg.r, cfg.q_eff)
    save_plan(plan, cfg.run_dir)
    return plan


def plan_only(cfg: RunConfig) -> dict:
    """Build (or load) the plan for cfg without evaluating; frees the model after."""
    cfg.validate()
    tok, model = load_dense(cfg)
    cfg = resolved_config(cfg, model)
    cfg.make_dirs()
    cfg.save()
    plan = build_pruned(cfg, model, tok)
    del model
    free_memory()
    return plan


def _cached(path: Path, fn):
    if path.exists():
        print(f"Reusing {path.name}")
        return json.loads(path.read_text())
    out = fn()
    atomic_json(path, out, indent=1)
    return out


def evaluate(cfg: RunConfig, model, tok, run_ppl=True, tasks=TASKS, task_limit=None):
    rd = Path(cfg.run_dir)
    ppl, task_metrics = None, None
    if run_ppl:
        tag = cfg.eval_max_windows or "all"
        ppl = _cached(rd / f"ppl_{cfg.eval_split}_{tag}.json",
                      lambda: perplexity(model, tok, cfg.eval_split, cfg.eval_seqlen,
                                         cfg.eval_max_windows))
        print(f"WikiText-2 {cfg.eval_split} ppl = {ppl['ppl']:.3f}")
    if tasks:
        scores = {}
        for task in tasks:
            protocol = task_protocol([task], task_limit, cfg.task_batch_size)
            raw_path = rd / f"lm_eval_{task}_{fingerprint(protocol)}.json"

            def evaluate_task():
                raw = run_lm_eval(model, tok, [task], batch_size=cfg.task_batch_size, limit=task_limit)
                extract_metrics(raw, [task])  # persist a stage only after its declared metric exists
                raw["wgns_protocol"] = protocol
                return raw

            raw = _cached(raw_path, evaluate_task)
            scores[task] = raw["results"][task]
        task_metrics = extract_metrics({"results": scores}, tasks)
        print("Task scores:", {t: round(task_metrics[t], 4) for t in tasks})
    return ppl, task_metrics


def resolved_config(cfg, model):
    """Identify the actual base weights before writing or reading any cached stage."""
    sha = getattr(model.config, "_commit_hash", None)
    if sha:
        return replace(cfg, revision=sha)
    # An explicit full revision is already immutable. Tiny/local stand-ins have no Hub hash.
    from .config import MODELS
    if cfg.model_key in MODELS and (len(cfg.revision) != 40 or
                                    any(c not in "0123456789abcdef" for c in cfg.revision.lower())):
        raise RuntimeError("Model did not expose a commit hash. Set revision to its full HF commit SHA.")
    return cfg


def run_condition(cfg: RunConfig, run_ppl=True, tasks=TASKS, task_limit=None,
                  save_checkpoint=False, log_row=True) -> dict:
    cfg.validate()
    tasks = tuple(tasks or ())
    protocol = task_protocol(tasks, task_limit, cfg.task_batch_size)
    set_seed(cfg.seed)
    timings = {}

    t = time.time()
    tok, model = load_dense(cfg)
    timings["load"] = round(time.time() - t, 1)
    cfg = resolved_config(cfg, model)
    cfg.make_dirs()
    cfg.save()
    atomic_json(cfg.run_dir / "environment.json", environment_info(), indent=1)
    print(f"=== {cfg.run_name} ===")

    if cfg.selector != "dense":
        t = time.time()
        build_pruned(cfg, model, tok)
        timings["prune"] = round(time.time() - t, 1)

    record = model_record(model, tok, cfg.revision)
    atomic_json(cfg.run_dir / "model_record.json", record, indent=1)
    print(f"MLP width {record['intermediate_size']}, total params {record['total_params']:,}")

    if save_checkpoint:
        save_pruned_checkpoint(model, tok, Path(cfg.run_dir) / "checkpoint")

    t = time.time()
    ppl, task_metrics = evaluate(cfg, model, tok, run_ppl, tasks, task_limit)
    timings["eval"] = round(time.time() - t, 1)

    row = make_row(cfg, record, ppl, task_metrics, timings, protocol)
    if log_row:
        append_row(row, cfg.out_root)
    del model
    free_memory()
    return row


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---- run grids ---------------------------------------------------------------------

RATIOS = (0.2, 0.3, 0.5)


def primary_grid(base: RunConfig, selectors=("count", "wanda_sp"), ratios=RATIOS) -> list:
    """Dense baseline + selectors x ratios for one model (q = r for count)."""
    grid = [replace(base, selector="dense", r=0.0, q=None)]
    for r in ratios:
        for s in selectors:
            grid.append(replace(base, selector=s, r=r, q=None))
    return grid
