#!/usr/bin/env python3
"""Offline checks of the supplied COE749 evidence; no model runs or downloads.

The default checks use only Python's standard library. Optional checkpoint
checks require PyTorch and use torch.load(weights_only=True). The verifier
never rewrites supplied evidence. Exit status is nonzero on inconsistency.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
import zipfile

TASKS = ("boolq", "piqa", "hellaswag", "winogrande", "arc_easy", "arc_challenge", "openbookqa")
PRIMARY = dict(zip(TASKS, ("acc", "acc_norm", "acc_norm", "acc", "acc_norm", "acc_norm", "acc_norm")))
SIZES = dict(zip(TASKS, (3270, 1838, 10042, 1267, 2376, 1172, 500)))
WIDTHS = {"Qwen/Qwen2.5-0.5B": 4864, "Qwen/Qwen2.5-3B": 11008}
EXPECTED_FLAG_CORRECTIONS = {
    ("Qwen/Qwen2.5-0.5B", "flap_wifv", 0.5, "arc_challenge"),
    ("Qwen/Qwen2.5-0.5B", "rownorm", 0.5, "arc_challenge"),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def row_key(row):
    return row["model"], row["selector"], float(row["r"])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Audit:
    def __init__(self, root):
        self.root = root
        self.errors = []
        self.details = {}
        self.comparisons = 0

    def check(self, condition, message):
        self.comparisons += 1
        if not condition:
            self.errors.append(message)

    def close(self, actual, expected, context, tolerance=1e-12):
        self.check(math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=tolerance),
                   f"{context}: found {actual!r}, expected {expected!r} (absolute tolerance {tolerance})")

    def section(self, name, function):
        try:
            function()
        except (OSError, ValueError, TypeError, KeyError, IndexError, AssertionError, ImportError,
                SyntaxError, StopIteration, zipfile.BadZipFile) as exc:
            self.errors.append(f"{name}: {type(exc).__name__}: {exc}")

    def manifest(self):
        manifest = read_json(self.root / "artifacts/source_manifest.json")
        files = manifest["files"]
        intentional = set(manifest.get("intentional_modifications", []))
        self.check(len(files) == 258, f"Source manifest must describe 258 supplied files; found {len(files)}")
        seen, changed, unchanged = set(), [], 0
        for record in files:
            rel = record["path"]
            pure = PurePosixPath(rel)
            self.check(not pure.is_absolute() and ".." not in pure.parts, f"Unsafe manifest path: {rel}")
            if pure.is_absolute() or ".." in pure.parts:
                continue
            self.check(rel not in seen, f"Duplicate source manifest path: {rel}")
            seen.add(rel)
            path = self.root / rel
            self.check(path.is_file(), f"Missing supplied source file: {rel}")
            if not path.is_file():
                continue
            matches = digest(path) == record["sha256"] and path.stat().st_size == record["size_bytes"]
            if matches:
                unchanged += 1
            else:
                changed.append(rel)
                self.check(rel in intentional, f"Unrecorded change to supplied file: {rel}")
                self.check(not rel.startswith("results/"), f"Original result evidence changed: {rel}")
        self.check(intentional <= seen, f"Intentional-modification paths absent from manifest: {sorted(intentional-seen)}")
        archive_records = manifest.get("additional_source_archives", [])
        for record in archive_records:
            archive_path = self.root / record["path"]
            self.check(archive_path.is_file(), f"Missing source archive: {record['path']}")
            if archive_path.is_file():
                self.check(digest(archive_path) == record["sha256"], f"Source archive hash mismatch: {record['path']}")
                self.check(archive_path.stat().st_size == record["size_bytes"], f"Source archive size mismatch: {record['path']}")
                with zipfile.ZipFile(archive_path) as archive:
                    for member in archive.infolist():
                        member_path = PurePosixPath(member.filename)
                        self.check(not member_path.is_absolute() and ".." not in member_path.parts,
                                   f"Unsafe archive member: {record['path']}:{member.filename}")
                    self.check(archive.testzip() is None, f"Corrupt ZIP member in {record['path']}")
        self.details["source_archives"] = {"verified": len(archive_records)}
        self.details["source_manifest"] = {"supplied_files": len(files), "byte_identical": unchanged,
                                           "intentional_changes": changed,
                                           "declared_intentional_modifications": sorted(intentional),
                                           "source_zip": manifest["source_zip"]}

    def notebooks(self):
        count = 0
        for name in ("main-runs.ipynb", "flap-runs.ipynb", "wgns_kaggle.ipynb"):
            path = self.root / "notebooks" / name
            notebook = read_json(path)
            self.check(notebook.get("nbformat") == 4, f"{name}: expected notebook format 4")
            for i, cell in enumerate(notebook["cells"]):
                if cell["cell_type"] == "code":
                    try:
                        ast.parse("".join(cell.get("source", [])), filename=f"{name}:cell{i}")
                    except SyntaxError as exc:
                        self.errors.append(f"{name}, code cell {i}: {exc}")
                    count += 1
        self.details["notebooks"] = {"valid_json_files": 3, "python_cells_checked": count}

    def metrics(self):
        self.rows = read_csv(self.root / "results/COE749_results_26_runs.csv")
        journal = [json.loads(line) for line in (self.root / "results/raw/results.jsonl").read_text().splitlines() if line.strip()]
        self.check(len(self.rows) == 26, f"Expected 26 result rows, found {len(self.rows)}")
        self.check(len(journal) == 20, f"Expected 20 raw journal records, found {len(journal)}")
        self.row_map = {row_key(row): row for row in self.rows}
        self.check(len(self.row_map) == len(self.rows), "Duplicate model/selector/rate result rows")
        journal_map = {row_key(row): row for row in journal}
        self.check(len(journal_map) == len(journal), "Duplicate raw journal conditions")
        expected = {(model, "dense", 0.0) for model in WIDTHS}
        expected |= {(model, selector, rate) for model in WIDTHS
                     for selector in ("count", "wanda_sp", "rownorm", "flap_wifv") for rate in (0.2, 0.3, 0.5)}
        self.check(set(self.row_map) == expected, "Result table does not contain the exact expected 26 conditions")
        self.check(set(journal_map) == {key for key in expected if key[1] != "flap_wifv"},
                   "Raw journal does not contain the exact expected 20 non-FLAP conditions")
        self.exact_se = {}
        task_count = 0
        for key, row in self.row_map.items():
            model, selector, rate = key
            width = WIDTHS[model] - math.floor(rate * WIDTHS[model])
            self.close(row["width"], width, f"Width for {key}")
            mean = sum(float(row[task]) for task in TASKS) / len(TASKS)
            self.close(row["task_mean"], mean, f"Seven-task mean for {key}", 0.000100001 if selector == "flap_wifv" else 1e-12)
            if selector == "flap_wifv":
                continue
            source = journal_map[key]
            run_dir = self.root / "results/raw/runs" / source["run_name"]
            for field in ("width", "ppl", "task_mean", *TASKS):
                self.close(row[field], source[field], f"CSV/journal {key}, {field}")
            ppl = read_json(run_dir / "ppl_test_all.json")
            self.close(row["ppl"], ppl["ppl"], f"PPL JSON {key}")
            self.close(ppl["ppl"], math.exp(ppl["mean_nll"]), f"exp(mean NLL) {key}")
            self.close(ppl["scored_tokens"], 298862, f"Scored tokens {key}")
            self.close(ppl["scored_tokens"], ppl["windows"] * (ppl["seqlen"] - 1), f"Window token count {key}")
            self.close(read_json(run_dir / "model_record.json")["intermediate_size"], width, f"Model-record width {key}")
            for task in TASKS:
                files = list(run_dir.glob(f"lm_eval_{task}_*.json"))
                self.check(len(files) == 1, f"Expected one raw {task} output for {source['run_name']}, found {len(files)}")
                if len(files) != 1:
                    continue
                raw = read_json(files[0])
                result = raw["results"][task]
                metric = PRIMARY[task]
                self.close(row[task], result[f"{metric},none"], f"Raw harness metric {key}, {task}")
                n = raw["n-samples"][task]["effective"]
                self.close(n, SIZES[task], f"Task example count {key}, {task}")
                self.close(raw["n-shot"][task], 0, f"Zero-shot protocol {key}, {task}")
                self.check(raw["lm_eval_version"] == "0.4.13", f"Unexpected harness version in {files[0].relative_to(self.root)}")
                se = result[f"{metric}_stderr,none"]
                p = float(row[task])
                self.close(se, math.sqrt(p * (1-p) / (n-1)), f"Harness SE formula {key}, {task}")
                self.exact_se[key + (task,)] = se
                task_count += 1
        self.details["metrics"] = {"conditions": len(self.rows), "raw_journal_rows": len(journal), "raw_task_outputs": task_count}

    def flap(self):
        notebook = read_json(self.root / "notebooks/flap-runs.ipynb")
        printed = "\n".join("".join(output.get("text", [])) for cell in notebook["cells"]
                            for output in cell.get("outputs", []))
        recovered, current = {}, None
        for line in printed.splitlines():
            match = re.match(r"Evaluating FLAP on (.+) at (\d+)%", line)
            if match:
                current = {"model": match[1], "selector": "flap_wifv", "r": int(match[2])/100}
            elif current is not None and line.startswith("MLP width "):
                current["width"] = int(line.split(" -> ")[1])
            elif current is not None and line.startswith("Task scores: "):
                current.update(ast.literal_eval(line.removeprefix("Task scores: ")))
            elif current is not None and line.startswith("Saved "):
                match = re.search(r"PPL ([\d.]+), mean ([\d.]+)", line)
                if match:
                    current.update(ppl=float(match[1]), task_mean=float(match[2]))
                    self.check(row_key(current) not in recovered, f"Duplicate FLAP printed condition {row_key(current)}")
                    recovered[row_key(current)] = current
                    current = None
        self.check(len(recovered) == 6, f"Expected six FLAP printed conditions, found {len(recovered)}")
        recovered_csv = read_csv(self.root / "results/FLAP_results_recovered.csv")
        self.check(len(recovered_csv) == 6, f"Expected six FLAP recovered CSV rows, found {len(recovered_csv)}")
        for row in [*self.rows, *recovered_csv]:
            if row["selector"] == "flap_wifv":
                source = recovered[row_key(row)]
                for field in ("width", "ppl", "task_mean", *TASKS):
                    self.close(row[field], source[field], f"FLAP printed output {row_key(row)}, {field}")
        self.details["flap"] = {"printed_conditions": len(recovered), "ppl_decimal_places": 3, "accuracy_decimal_places": 4,
                                "raw_json_available": False}

    def standard_errors(self):
        original_path = self.root / "results/task_standard_errors.csv"
        original = read_csv(original_path)
        corrected = read_csv(self.root / "results/derived/task_standard_errors_corrected.csv")
        corrections = read_json(self.root / "results/derived/task_standard_errors_corrections.json")
        self.check(len(original) == len(corrected) == 208, "Expected 208 original and corrected standard-error rows")
        self.check(corrections["source_sha256"] == digest(original_path), "Corrections JSON source hash differs from original SE CSV")
        changed = set()
        for old, new in zip(original, corrected):
            key, task = row_key(old), old["task"]
            row = self.row_map[key]
            for field in old:
                if field != "within_2se_of_chance":
                    self.check(old[field] == new[field], f"Derived SE table changed numerical/metadata field {key}, {task}, {field}")
            if task == "seven_task_mean":
                expected = math.sqrt(sum(float(row[t])*(1-float(row[t]))/(SIZES[t]-1) for t in TASKS))/7
                self.close(old["stderr"], expected, f"Macro-mean SE {key}", 5.000001e-7)
                self.close(old["accuracy"], row["task_mean"], f"Macro-mean accuracy {key}")
                self.close(old["n"], sum(SIZES.values()), f"Macro-mean example total {key}")
                self.check(old == new, f"Mean row changed in derived SE CSV: {key}")
                continue
            p, n = float(row[task]), SIZES[task]
            expected = math.sqrt(p*(1-p)/(n-1))
            self.close(old["stderr"], expected, f"Task SE {key}, {task}", 5.000001e-7)
            self.close(old["accuracy"], p, f"Task SE accuracy {key}, {task}")
            self.close(old["n"], n, f"Task SE sample size {key}, {task}")
            if key[1] != "flap_wifv":
                self.close(old["stderr"], self.exact_se[key+(task,)], f"Raw harness SE {key}, {task}", 5.000001e-7)
            flag = str(abs(p-float(old["chance_or_majority"])) <= 2*expected)
            self.check(new["within_2se_of_chance"] == flag, f"Incorrect derived within-two-SE flag {key}, {task}")
            if old["within_2se_of_chance"] != new["within_2se_of_chance"]:
                changed.add(key+(task,))
        self.check(changed == EXPECTED_FLAG_CORRECTIONS, f"Unexpected descriptive-flag correction set: {sorted(changed)}")
        self.details["standard_errors"] = {"rows": len(original), "original_preserved": True,
                                           "derived_boolean_corrections": len(changed),
                                           "interpretation": "Sampling SEs, not paired significance tests or calibration-seed uncertainty."}

    def checkpoint(self, archive_path):
        try:
            import torch
        except ImportError as exc:
            raise ImportError("--checkpoint requires PyTorch; the default checks do not") from exc
        archive_path = archive_path if archive_path.is_absolute() else self.root / archive_path
        diagnostics = read_csv(self.root / "results/lost_scores_all_plans.csv")
        overlap = read_csv(self.root / "results/selector_overlap.csv")
        fields = ("max_score", "max_lost_score", "lost_score_mass", "lost_top0.001", "lost_top0.01", "marks_on_removed_frac")
        with zipfile.ZipFile(archive_path) as archive:
            names = archive.namelist()
            def load(suffix):
                matches = [name for name in names if name == suffix or name.endswith("/"+suffix)]
                if len(matches) != 1:
                    raise ValueError(f"Checkpoint needs one {suffix}; found {len(matches)}")
                return torch.load(io.BytesIO(archive.read(matches[0])), map_location="cpu", weights_only=True)
            plans, by_key = {}, {}
            for row in diagnostics:
                run, layer = row["run_name"], int(row["layer"])
                if run not in plans:
                    plans[run] = load(f"runs/{run}/plan.pt")
                plan = plans[run]
                by_key[row_key(row)] = plan
                self.check(plan["selector"] == row["selector"] and plan["r"] == float(row["r"]), f"Plan condition differs: {run}")
                for field in fields:
                    supplied, stored = row.get(field), plan["layer_stats"][layer].get(field)
                    if supplied in (None, "") and stored is None:
                        continue
                    self.close(supplied, stored, f"Stored plan diagnostic {run}, layer {layer}, {field}", 0)
            self.check(len(plans) == 18 and len(diagnostics) == 540, "Expected 18 formal plans and 540 diagnostic rows")
            for row in overlap:
                model, rate, layer = row["model"], float(row["r"]), int(row["layer"])
                sets = [set(by_key[model, selector, rate]["removed"][layer].tolist()) for selector in ("count", "wanda_sp", "rownorm")]
                c, w, n = sets
                values = {"removed_per_layer": len(c), "count_only": len(c-w), "wanda_sp_only": len(w-c),
                          "jaccard_count_wanda_sp": len(c&w)/len(c|w), "jaccard_rownorm_wanda_sp": len(n&w)/len(n|w)}
                for field, value in values.items():
                    self.close(row[field], value, f"Recomputed overlap {model}, {rate}, layer {layer}, {field}", 5.000001e-7)
            for run, plan in plans.items():
                width, after = plan["width_before"], plan["width_after"]
                self.check(set(plan["removed"]) == set(plan["kept"]) == set(plan["layer_stats"]), f"Plan layer keys differ: {run}")
                for layer, removed in plan["removed"].items():
                    rm, keep = removed.tolist(), plan["kept"][layer].tolist()
                    self.check(len(rm) == width-after and len(keep) == after, f"Plan width mismatch: {run}, layer {layer}")
                    self.check(rm == sorted(rm) and keep == sorted(keep), f"Unsorted plan indices: {run}, layer {layer}")
                    self.check(set(rm).isdisjoint(keep) and set(rm)|set(keep) == set(range(width)), f"Invalid plan partition: {run}, layer {layer}")
            calibration = []
            for meta_path in sorted((self.root / "results/raw/calib").glob("*/samples.json")):
                tensor = load(f"calib/{meta_path.parent.name}/input_ids.pt")
                self.check(list(tensor.shape) == [128, 2048] and tensor.dtype == torch.int64, f"Invalid formal calibration tensor: {meta_path.parent.name}")
                calibration.append({"tag": meta_path.parent.name, "sha256": hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()})
            self.check(len(calibration) == 2 and len({item["sha256"] for item in calibration}) == 1, "Expected two identical formal calibration draws")
        self.details["checkpoint"] = {"archive": str(archive_path.relative_to(self.root)) if archive_path.is_relative_to(self.root) else archive_path.name,
                                       "sha256": digest(archive_path), "formal_plans": len(plans), "diagnostic_rows": len(diagnostics),
                                       "overlap_rows": len(overlap), "calibration_tensors": calibration,
                                       "scope": "Stored statistics and actual saved neuron indices; no model or activation rerun."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="Repository root")
    parser.add_argument("--checkpoint", type=Path, help="Also verify a supplied checkpoint ZIP (requires PyTorch)")
    parser.add_argument("--json", action="store_true", help="Print the complete machine-readable report")
    args = parser.parse_args()
    audit = Audit(args.root.resolve())
    for name in ("manifest", "notebooks", "metrics", "flap", "standard_errors"):
        audit.section(name, getattr(audit, name))
    if args.checkpoint:
        audit.section("checkpoint", lambda: audit.checkpoint(args.checkpoint))
    report = {"passed": not audit.errors, "comparisons": audit.comparisons, "checks": audit.details, "errors": audit.errors,
              "scope": "Verifies supplied artifacts and documented derivations offline; does not rerun experiments or certify historical execution."}
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"{'PASS' if report['passed'] else 'FAIL'}: {audit.comparisons} checks; {len(audit.errors)} errors")
        for name, detail in audit.details.items():
            print(f"  {name}: {json.dumps(detail, sort_keys=True)}")
        for error in audit.errors:
            print(f"  ERROR: {error}", file=sys.stderr)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
