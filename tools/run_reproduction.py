#!/usr/bin/env python3
"""Rerun the paper protocol in a new output directory; never import old scores.

Uses the supplied calibration tokens and model pins. FLAP definitions are loaded
from the unchanged original notebook so there is one source of that method.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
MODEL_IDS = {"qwen": "Qwen/Qwen2.5-0.5B", "qwen3b": "Qwen/Qwen2.5-3B"}
RATES = (0.20, 0.30, 0.50)
FORMAL = dict(seed=0, calib_nsamples=128, calib_seqlen=2048,
              eval_seqlen=2048, eval_split="test", dtype="float16", task_batch_size=2)
MARKER = "reproduction_manifest.json"


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_sources():
    """Check provenance before reading the exact inputs and original FLAP cells."""
    manifest = json.loads((ROOT / "artifacts/source_manifest.json").read_text())
    archive_info = next(item for item in manifest["additional_source_archives"]
                        if item["path"] == "artifacts/wgns_d1_20runs.zip")
    archive = (ROOT / archive_info["path"]).read_bytes()
    if sha256(archive) != archive_info["sha256"]:
        raise ValueError("Original checkpoint archive checksum does not match its manifest.")
    notebook_path = "notebooks/flap-runs.ipynb"
    notebook_bytes = (ROOT / notebook_path).read_bytes()
    notebook_info = next(item for item in manifest["files"] if item["path"] == notebook_path)
    if sha256(notebook_bytes) != notebook_info["sha256"]:
        raise ValueError("Original FLAP notebook has changed; restore the supplied notebook.")
    notebook = json.loads(notebook_bytes)
    cells = {}
    for label in ("D.2a", "D.2b", "D.2c"):
        matches = ["".join(cell["source"]) for cell in notebook["cells"]
                   if cell["cell_type"] == "code"
                   and "".join(cell["source"]).startswith("# " + label + " ")]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one original FLAP {label} cell.")
        ast.parse(matches[0])
        cells[label] = matches[0]
    inputs = {}
    with zipfile.ZipFile(io.BytesIO(archive)) as source:
        pins = json.loads(source.read("wgns_out/model_revisions.json"))
        published_pins = json.loads((ROOT / "results/raw/model_revisions.json").read_text())
        if pins != published_pins:
            raise ValueError("Archive model revisions differ from the published run records.")
        for selector in ("count", "wanda_sp"):
            report = json.loads(source.read(f"wgns_out/checks_qwen_{selector}_r0.2.json"))
            if report.get("all_passed") is not True or report.get("revision") != pins["qwen"]:
                raise ValueError(f"Archived {selector} structural pilot is missing or unsuccessful.")
        for key, model_id in MODEL_IDS.items():
            candidates = []
            for name in source.namelist():
                if not (name.startswith(f"wgns_out/calib/{key}_n128_L2048_draw0_")
                        and name.endswith("/samples.json")):
                    continue
                meta = json.loads(source.read(name))
                expected = {"tokenizer": model_id, "tokenizer_revision": pins[key],
                            "seed": 0, "nsamples": 128, "seqlen": 2048,
                            "dataset_revision": "aa4cb21bdc20c67bec1d96093b307ff3ccc3db08"}
                if any(meta.get(field) != value for field, value in expected.items()):
                    raise ValueError(f"Unexpected calibration metadata: {name}")
                if len(meta.get("samples", [])) != 128:
                    raise ValueError(f"Incomplete sampling records: {name}")
                token_path = name.removesuffix("samples.json") + "input_ids.pt"
                candidates.append(dict(metadata=source.read(name), tokens=source.read(token_path),
                                       archive_member=token_path))
            if len(candidates) != 1:
                raise ValueError(f"Expected one original formal calibration tensor for {key}.")
            inputs[key] = candidates[0]
    code_digest = hashlib.sha256()
    for path in [*sorted((ROOT / "wgns").glob("*.py")), Path(__file__).resolve()]:
        code_digest.update(str(path.relative_to(ROOT)).encode())
        code_digest.update(path.read_bytes())
    provenance = dict(archive_sha256=sha256(archive), flap_notebook_sha256=sha256(notebook_bytes),
                      implementation_sha256=code_digest.hexdigest())
    return pins, inputs, cells, provenance


def conditions(base):
    from dataclasses import replace
    return [replace(base, selector="dense", r=0.0)] + [
        replace(base, selector=selector, r=rate, q=None)
        for rate in RATES for selector in ("count", "wanda_sp", "rownorm")]


def prepare_output(output, bases, pins, inputs, record, resume):
    """Import only raw token inputs into current identities, never computed caches."""
    if output.exists():
        if not resume:
            raise ValueError(f"Output exists: {output}. Choose a new directory, or use --resume.")
        marker = output / MARKER
        if not marker.is_file() or json.loads(marker.read_text()) != record:
            raise ValueError("Resume requires this runner's output with the same inputs, code and environment. "
                             "Use a new directory after changing any of them.")
        if json.loads((output / "model_revisions.json").read_text()) != pins:
            raise ValueError("Model pins changed in the reproduction output.")
        for key, base in bases.items():
            for filename, field in (("input_ids.pt", "tokens"), ("samples.json", "metadata")):
                if (base.calib_dir / filename).read_bytes() != inputs[key][field]:
                    raise ValueError(f"Imported calibration input changed for {key}.")
        return
    if resume:
        raise ValueError("--resume requires an existing output from this runner.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "output"
        staged.mkdir()
        (staged / "model_revisions.json").write_text(json.dumps(pins, indent=2) + "\n")
        for key, base in bases.items():
            destination = staged / base.calib_dir.relative_to(output)
            destination.mkdir(parents=True)
            (destination / "input_ids.pt").write_bytes(inputs[key]["tokens"])
            (destination / "samples.json").write_bytes(inputs[key]["metadata"])
        (staged / MARKER).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New directory for new measurements; outside the repository")
    parser.add_argument("--models", nargs="+", choices=list(MODEL_IDS), default=list(MODEL_IDS))
    parser.add_argument("--group", choices=("all", "non-flap", "flap"), default="all")
    parser.add_argument("--resume", action="store_true", help="Continue this runner's own interrupted output")
    parser.add_argument("--check", action="store_true", help="Validate inputs and list the complete grid; no ML imports or writes")
    args = parser.parse_args()
    pins, inputs, flap_cells, provenance = load_sources()
    print("Verified original model pins, calibration sources, structural pilot reports and FLAP code.")
    if args.check:
        for key in dict.fromkeys(args.models):
            if args.group != "flap":
                print(f"{key}: dense + count/wanda_sp/rownorm at 20%, 30%, 50% (10 conditions)")
            if args.group != "non-flap":
                print(f"{key}: FLAP at 20%, 30%, 50% (3 conditions)")
        print("Check only: no outputs created, no models downloaded or evaluated.")
        return
    if args.output is None:
        parser.error("--output is required unless --check is selected")
    output = args.output.expanduser().resolve()
    if output == ROOT or ROOT in output.parents:
        parser.error("Choose an output directory outside the repository to preserve published evidence")
    import torch
    from importlib.metadata import version
    from wgns.config import RunConfig, environment_info
    from wgns.results import is_done, results_table
    from wgns.run import run_condition
    from wgns.toy_check import run_toy_check

    def require_gpu():
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA GPU is required for these formal FP16 model evaluations.")

    def ensure_harness():
        if version("lm-eval") != "0.4.13":
            raise RuntimeError("Install lm-eval[hf]==0.4.13 before running; no packages are installed automatically.")
        from lm_eval.models.huggingface import HFLM  # noqa: F401

    require_gpu()
    ensure_harness()
    bases = {key: RunConfig(model_key=key, revision=pins[key], out_root=str(output), **FORMAL)
             for key in MODEL_IDS}
    token_hashes = {}
    for key, item in inputs.items():
        ids = torch.load(io.BytesIO(item["tokens"]), map_location="cpu", weights_only=True)
        if ids.dtype != torch.long or tuple(ids.shape) != (128, 2048):
            raise ValueError(f"Invalid original calibration tensor for {key}")
        token_hashes[key] = sha256(ids.contiguous().numpy().tobytes())
    record = dict(format_version=1, provenance=provenance, formal_settings=FORMAL,
                  model_revisions=pins, calibration_token_sha256=token_hashes,
                  environment=environment_info(), rates=list(RATES),
                  note="New measurements. Only original pins and raw calibration inputs were imported.")
    prepare_output(output, bases, pins, inputs, record, args.resume)
    run_toy_check()
    namespace = dict(REVISION=pins, require_gpu=require_gpu, ensure_harness=ensure_harness,
                     formal_config=lambda key: bases[key])
    for label in ("D.2a", "D.2b", "D.2c"):
        exec(compile(flap_cells[label], f"notebooks/flap-runs.ipynb:{label}", "exec"), namespace)
    for key in dict.fromkeys(args.models):
        if args.group != "flap":
            for cfg in conditions(bases[key]):
                if is_done(cfg):
                    print("Already complete in this reproduction:", cfg.run_name)
                    continue
                run_condition(cfg)
                if not is_done(cfg):
                    raise RuntimeError(f"Incomplete condition: {cfg.run_name}")
        if args.group != "non-flap":
            namespace["run_flap_grid"](key, RATES)
    table = results_table(output, formal_only=True)
    table.to_csv(output / "reproduction_results.csv", index=False)
    print(f"Saved {len(table)} new/previously resumed conditions to {output}. "
          "A complete two-model run has 26 conditions.")


if __name__ == "__main__":
    main()
