"""Zero-shot tasks through the LM Evaluation Harness (version pinned in requirements).

Both acc and acc_norm are stored when the harness reports them. PRIMARY_METRIC
decides which one enters the report tables and the unweighted mean; confirm
this mapping once and keep it fixed for every run.
"""
from __future__ import annotations

import math
import time
from .config import atomic_json, package_version

TASKS = ["boolq", "piqa", "hellaswag", "winogrande", "arc_easy", "arc_challenge", "openbookqa"]

PRIMARY_METRIC = {
    "boolq": "acc",
    "piqa": "acc_norm",
    "hellaswag": "acc_norm",
    "winogrande": "acc",
    "arc_easy": "acc_norm",
    "arc_challenge": "acc_norm",
    "openbookqa": "acc_norm",
}


def task_protocol(tasks, limit, batch_size):
    tasks = list(tasks or [])
    if len(set(tasks)) != len(tasks):
        raise ValueError("Duplicate task in the requested evaluation")
    if limit is not None and limit <= 0:
        raise ValueError("task_limit must be positive")
    return {"tasks": tasks, "primary_metric": {t: PRIMARY_METRIC[t] for t in tasks},
            "limit": limit, "num_fewshot": 0, "batch_size": batch_size,
            "lm_eval": package_version("lm-eval") if tasks else None}


def run_lm_eval(model, tok, tasks=TASKS, batch_size=2, limit=None) -> dict:
    """Run zero-shot tasks on an already-loaded (possibly pruned) model."""
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    t0 = time.time()
    lm = HFLM(pretrained=model, tokenizer=tok, batch_size=batch_size)
    res = lm_eval.simple_evaluate(model=lm, tasks=list(tasks), num_fewshot=0,
                                  limit=limit, log_samples=False)
    res.pop("samples", None)
    res["wgns_seconds"] = round(time.time() - t0, 1)
    res["wgns_limit"] = limit
    res["wgns_lm_eval_version"] = package_version("lm-eval")
    return res


def extract_metrics(res: dict, tasks=TASKS) -> dict:
    """Flatten harness output to {task_acc, task_acc_norm, task (primary), mean}."""
    out = {}
    primaries = []
    for t in tasks:
        r = res["results"].get(t, {})
        for metric in ("acc", "acc_norm"):
            v = r.get(f"{metric},none", r.get(metric))
            if v is not None:
                out[f"{t}_{metric}"] = float(v)
        key = f"{t}_{PRIMARY_METRIC[t]}"
        if key not in out:
            raise ValueError(f"{t}: harness did not return required {PRIMARY_METRIC[t]}")
        p = out[key]
        if not math.isfinite(p) or not 0 <= p <= 1:
            raise ValueError(f"{t}: invalid {PRIMARY_METRIC[t]} score {p}")
        out[t] = p
        primaries.append(p)
    out["task_mean"] = sum(primaries) / len(primaries) if primaries else None
    return out


def save_raw(res: dict, path) -> None:
    atomic_json(path, res, indent=1)
