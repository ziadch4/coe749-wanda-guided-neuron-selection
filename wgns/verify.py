"""The three checks to pass before scaling up.

1. r = 0 reproduces the dense logits.
2. r > 0 matches a dense reference whose selected intermediate activations are
   zeroed (fixed inputs, recorded tolerance).
3. Surviving weights equal the original values exactly, the saved width is
   updated, and reloading from disk reproduces the pruned logits.

All three run on ONE model object to save GPU memory: reference logits are
computed first, then the model is pruned in place.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from .model_io import _dtype_kwarg, mlp_blocks, mlp_param_count, model_device
from .pruning import apply_plan, make_plan, save_pruned_checkpoint


@torch.no_grad()
def logits_of(model, input_ids: torch.Tensor) -> torch.Tensor:
    out = model(input_ids=input_ids.to(model_device(model)), use_cache=False)
    return out.logits.float().cpu()


@torch.no_grad()
def zeroed_reference_logits(model, plan: dict, input_ids) -> torch.Tensor:
    """Dense model with the planned neurons' down_proj inputs set to zero."""
    handles = []
    for l, b in enumerate(mlp_blocks(model)):
        removed = plan["removed"][l].to(model_device(model))

        def hook(module, inputs, removed=removed):
            x = inputs[0].clone()
            x[..., removed] = 0
            return (x,) + tuple(inputs[1:])

        handles.append(b.down_proj.register_forward_pre_hook(hook))
    try:
        return logits_of(model, input_ids)
    finally:
        for h in handles:
            h.remove()


def compare_logits(a: torch.Tensor, b: torch.Tensor, tol: float) -> dict:
    diff = (a - b).abs()
    return {
        "max_abs_diff": diff.max().item(),
        "mean_abs_diff": diff.mean().item(),
        "argmax_agree": (a.argmax(-1) == b.argmax(-1)).float().mean().item(),
        "tol": tol,
        "passed": bool(diff.max().item() <= tol),
    }


def snapshot_mlp(model) -> list[dict]:
    """CPU copy of every MLP weight, for the exact-survivor check."""
    return [{n: getattr(b, n).weight.detach().cpu().clone()
             for n in ("gate_proj", "up_proj", "down_proj")} for b in mlp_blocks(model)]


def check_survivors(snapshot: list[dict], model, plan: dict) -> bool:
    for l, b in enumerate(mlp_blocks(model)):
        kept = plan["kept"][l]
        orig = snapshot[l]
        ok = (torch.equal(b.gate_proj.weight.cpu(), orig["gate_proj"][kept])
              and torch.equal(b.up_proj.weight.cpu(), orig["up_proj"][kept])
              and torch.equal(b.down_proj.weight.cpu(), orig["down_proj"][:, kept]))
        if not ok:
            print(f"  survivor weights differ in layer {l}")
            return False
    return True


def expected_mlp_param_loss(model, n_removed: int) -> int:
    """Bias-free MLP: each removed neuron drops one row of gate/up and one column of down."""
    blocks = mlp_blocks(model)
    d = blocks[0].down_proj.out_features
    return len(blocks) * 3 * n_removed * d


def single_layer_check(model, layer: int, norm: torch.Tensor, selector: str, r: float,
                       q: float | None, input_ids, tol: float) -> dict:
    """Prune only `layer` and compare with the dense model zeroing that layer's neurons.

    NOTE: leaves the model with one pruned layer (config width is NOT updated),
    so reload the model after this check.
    """
    from .pruning import plan_layer, prune_block

    blocks = mlp_blocks(model)
    kept, removed, _ = plan_layer(blocks[layer].down_proj.weight, norm, selector, r, q)
    empty = torch.empty(0, dtype=torch.long)
    plan = {"removed": {l: (removed if l == layer else empty) for l in range(len(blocks))}}
    ref = zeroed_reference_logits(model, plan, input_ids)
    orig = {n: getattr(blocks[layer], n).weight.detach().cpu().clone()
            for n in ("gate_proj", "up_proj", "down_proj")}
    prune_block(blocks[layer], kept)
    rep = compare_logits(logits_of(model, input_ids), ref, tol)
    b = blocks[layer]
    rep["shapes"] = {n: tuple(getattr(b, n).weight.shape) for n in ("gate_proj", "up_proj", "down_proj")}
    rep["survivors_exact"] = (torch.equal(b.gate_proj.weight.cpu(), orig["gate_proj"][kept])
                              and torch.equal(b.up_proj.weight.cpu(), orig["up_proj"][kept])
                              and torch.equal(b.down_proj.weight.cpu(), orig["down_proj"][:, kept]))
    rep["n_removed"] = len(removed)
    return rep


def run_checks(model, tok, norms: dict, selector: str, r: float, q: float | None,
               input_ids: torch.Tensor, tmp_dir, tol: float) -> dict:
    """Run all three checks. NOTE: leaves `model` pruned at ratio r."""
    report = {"selector": selector, "r": r, "q": q, "tol": tol}

    dense_logits = logits_of(model, input_ids)
    assert torch.isfinite(dense_logits).all(), "dense logits contain NaN/Inf (try float32)"

    # 1) r = 0 reproduces dense logits (slicing with every index kept is a no-op)
    plan0 = make_plan(model, norms, selector, 0.0, q)
    apply_plan(model, plan0)
    report["r0"] = compare_logits(logits_of(model, input_ids), dense_logits, tol=0.0)

    # 2) r > 0 matches the zeroed dense reference
    plan = make_plan(model, norms, selector, r, q)
    ref = zeroed_reference_logits(model, plan, input_ids)
    snap = snapshot_mlp(model)
    params_before = mlp_param_count(model)
    apply_plan(model, plan)
    pruned_logits = logits_of(model, input_ids)
    report["zeroed_ref"] = compare_logits(pruned_logits, ref, tol)

    # 3) exact survivors, width, param count, reload
    n_removed = plan["width_before"] - plan["width_after"]
    report["survivors_exact"] = check_survivors(snap, model, plan)
    report["width_before"], report["width_after"] = plan["width_before"], plan["width_after"]
    report["config_width_updated"] = model.config.intermediate_size == plan["width_after"]
    report["mlp_param_loss"] = params_before - mlp_param_count(model)
    report["mlp_param_loss_expected"] = expected_mlp_param_loss(model, n_removed)
    del snap

    tmp_dir = Path(tmp_dir)
    save_pruned_checkpoint(model, tok, tmp_dir)
    dtype = next(model.parameters()).dtype
    reloaded = AutoModelForCausalLM.from_pretrained(tmp_dir, **_dtype_kwarg(dtype))
    reloaded.to(model_device(model)).eval()
    report["reload"] = compare_logits(logits_of(reloaded, input_ids), pruned_logits, tol=0.0)
    del reloaded
    shutil.rmtree(tmp_dir, ignore_errors=True)

    report["all_passed"] = bool(
        report["r0"]["passed"] and report["zeroed_ref"]["passed"] and report["survivors_exact"]
        and report["config_width_updated"]
        and report["mlp_param_loss"] == report["mlp_param_loss_expected"]
        and report["reload"]["passed"]
    )
    return report


def print_report(rep: dict) -> None:
    print(f"r=0 vs dense      : max diff {rep['r0']['max_abs_diff']:.3g} -> {rep['r0']['passed']}")
    z = rep["zeroed_ref"]
    print(f"pruned vs zeroed  : max diff {z['max_abs_diff']:.3g} (tol {z['tol']}), "
          f"argmax agree {z['argmax_agree']:.4f} -> {z['passed']}")
    print(f"survivors exact   : {rep['survivors_exact']}")
    print(f"width             : {rep['width_before']} -> {rep['width_after']} "
          f"(config updated: {rep['config_width_updated']})")
    print(f"MLP params lost   : {rep['mlp_param_loss']:,} (expected {rep['mlp_param_loss_expected']:,})")
    print(f"reload vs pruned  : max diff {rep['reload']['max_abs_diff']:.3g} -> {rep['reload']['passed']}")
    print("ALL PASSED" if rep["all_passed"] else "SOME CHECKS FAILED")
