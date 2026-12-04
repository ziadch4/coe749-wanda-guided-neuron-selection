"""One results row per run, appended to results.jsonl under out_root.

JSONL is the row journal, published atomically after each completed condition.
results_table() reads it back, keeps the latest row for each run and evaluation protocol, and returns
a pandas DataFrame for tables and plots.
"""
from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path

from filelock import FileLock

from .config import _atomic_file, fingerprint
from .eval_tasks import TASKS, task_protocol


ROW_COLUMNS = [
    "run_name", "model", "commit_hash", "selector", "q", "r", "calib_draw", "calib_mode",
    "calib_nsamples", "calib_seqlen", "width", "total_params", "mlp_params",
    "ppl_split", "ppl", "task_mean",
    "boolq", "piqa", "hellaswag", "winogrande", "arc_easy", "arc_challenge", "openbookqa",
]


def make_row(cfg, record: dict, ppl: dict | None, task_metrics: dict | None,
             timings: dict, protocol: dict) -> dict:
    row = {
        "run_name": cfg.run_name,
        "result_id": fingerprint([cfg.run_name, protocol, ppl is not None]),
        "eval_protocol": protocol,
        "task_limit": protocol["limit"],
        "scored_tokens": ppl["scored_tokens"] if ppl else None,
        "eval_seqlen": cfg.eval_seqlen,
        "dtype": cfg.dtype,
        "seed": cfg.seed,
        "model": cfg.model_id,
        "commit_hash": record.get("commit_hash") or cfg.revision,
        "selector": cfg.selector,
        "q": cfg.q_eff if cfg.selector == "count" else None,
        "r": cfg.r,
        "calib_draw": cfg.calib_draw if cfg.selector != "dense" else None,
        "calib_mode": cfg.calib_mode if cfg.selector != "dense" else None,
        "calib_nsamples": cfg.calib_nsamples if cfg.selector != "dense" else None,
        "calib_seqlen": cfg.calib_seqlen if cfg.selector != "dense" else None,
        "width": record["intermediate_size"],
        "total_params": record["total_params"],
        "mlp_params": record["mlp_params"],
        "ppl_split": ppl["split"] if ppl else None,
        "ppl": ppl["ppl"] if ppl else None,
        "ppl_windows": ppl["windows"] if ppl else None,
        "eval_max_windows": cfg.eval_max_windows,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "timings_s": timings,
    }
    if task_metrics:
        row.update(task_metrics)
    return row


def append_row(row: dict, out_root) -> Path:
    p = Path(out_root) / "results.jsonl"
    p.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(p.with_suffix(".lock")):
        with _atomic_file(p, "w") as f:
            if p.exists():
                with p.open() as previous:
                    shutil.copyfileobj(previous, f)
            f.write(json.dumps(row, default=str, allow_nan=False) + "\n")
    return p


def _finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def _complete(row, need_tasks):
    if (row.get("eval_max_windows") is not None or not _finite(row.get("ppl"))
            or row["ppl"] <= 0 or (row.get("scored_tokens") or 0) <= 0):
        return False
    if not need_tasks:
        return True
    protocol = row.get("eval_protocol") or {}
    if (protocol.get("limit") is not None or protocol.get("tasks") != TASKS or
            not _finite(row.get("task_mean"))):
        return False
    return all(_finite(row.get(t)) and 0 <= row[t] <= 1 for t in TASKS) and math.isclose(
        row["task_mean"], sum(row[t] for t in TASKS) / len(TASKS), abs_tol=1e-12)


def is_done(cfg, need_tasks: bool = True) -> bool:
    """A skip requires the same condition and all requested unlimited measurements."""
    p = Path(cfg.out_root) / "results.jsonl"
    if not p.exists():
        return False
    expected = task_protocol(TASKS, None, cfg.task_batch_size)
    name = cfg.run_name
    with p.open() as source:
        for line in source:
            if line.strip():
                row = json.loads(line)
                if (row.get("run_name") == name and row.get("ppl_split") == cfg.eval_split and
                        (not need_tasks or row.get("eval_protocol") == expected) and
                        _complete(row, need_tasks)):
                    return True
    return False


def results_table(out_root, latest_only: bool = True, formal_only: bool = False):
    import pandas as pd

    p = Path(out_root) / "results.jsonl"
    if not p.exists():
        return pd.DataFrame(columns=ROW_COLUMNS)
    rows = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    if formal_only:
        rows = [row for row in rows if row.get("ppl_split") == "test" and _complete(row, True)]
    if not rows:
        return pd.DataFrame(columns=ROW_COLUMNS)
    df = pd.DataFrame(rows)
    if latest_only:
        # Keep limited, task-subset, and full evaluations as distinct measurements.
        keys = [r.get("result_id") or r["run_name"] for r in rows]
        df = df.loc[~pd.Index(keys).duplicated(keep="last")]
    cols = [c for c in ROW_COLUMNS if c in df.columns]
    return df[cols + [c for c in df.columns if c not in cols]]
