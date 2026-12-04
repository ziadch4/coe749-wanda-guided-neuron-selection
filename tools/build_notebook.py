"""Generate notebooks/wgns_kaggle.ipynb from the cell list below.

Edit the cells here, then run:  python tools/build_notebook.py
"""
import json
from pathlib import Path

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md("""
# COE749 · Wanda-guided neuron selection · Kaggle driver

Start on CPU with **0.1–0.4 and A.1**. Attach the reviewed code as a private Kaggle Dataset. The toy check needs only PyTorch and the code. For A.2 onward, turn on Internet and select an available GPU. Give the notebook access to the Kaggle secret `HF_TOKEN` for gated Llama downloads.

Run just the cells for the current checkpoint. A new session loses Python variables. Attach previous notebook outputs, set `RESTORE_FROM` in 0.3, and rerun section 0. For the B pilot also reload Qwen via A.2. C, E and F each start from their own setup cell. D uses the checkpoint selected in C.1. Save a notebook version **with output files** and verify that its Output lists `wgns_out` before ending the session.
""")

md("""
## 0 · Setup
""")

code("""
# 0.1 Define the optional evaluation install. It first runs in B.9.
from importlib import metadata
import subprocess
import sys

def ensure_harness():
    try:
        pinned = metadata.version("lm-eval") == "0.4.13"
    except metadata.PackageNotFoundError:
        pinned = False
    if pinned:
        try:
            from lm_eval.models.huggingface import HFLM
            return
        except ImportError:
            pass
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet",
                    "lm_eval[hf]==0.4.13"], check=True)
    from lm_eval.models.huggingface import HFLM
    if metadata.version("lm-eval") != "0.4.13":
        raise RuntimeError("Restart the session and rerun section 0 to use lm-eval 0.4.13.")

print("Setup ready. The toy check does not install the evaluation harness.")
""")

code("""
# 0.2 Locate one package, as an unpacked folder or an attached code ZIP
from pathlib import Path
from zipfile import ZipFile
import sys

INPUT_ROOT = Path("/kaggle/input")
CODE_SOURCE = None  # Set exact package parent or ZIP path if more than one is listed.
if CODE_SOURCE is None:
    choices = sorted({p.parent.parent for p in INPUT_ROOT.rglob("wgns/__init__.py")})
    for archive in sorted(INPUT_ROOT.rglob("wgns-code*.zip")):
        with ZipFile(archive) as z:
            if "wgns/__init__.py" in z.namelist():
                choices.append(archive)
    if len(choices) != 1:
        raise RuntimeError(f"Found {len(choices)} packages: {choices}. Attach the reviewed "
                           "wgns-code dataset, or set CODE_SOURCE to its exact path.")
    CODE_SOURCE = choices[0]
CODE_DIR = Path(CODE_SOURCE).resolve()
if CODE_DIR.suffix.lower() == ".zip":
    with ZipFile(CODE_DIR) as z:
        if "wgns/__init__.py" not in z.namelist():
            raise ValueError("Expected wgns/__init__.py at the root of the code ZIP.")
elif not (CODE_DIR / "wgns" / "__init__.py").is_file():
    raise ValueError("Choose the folder that contains wgns/ or the code ZIP itself.")
sys.path.insert(0, str(CODE_DIR))
import wgns
if Path(wgns.__file__).parent.parent.resolve() != CODE_DIR:
    raise RuntimeError("Another wgns package is already imported. Restart the session.")
if getattr(wgns, "__version__", None) != "1.1.0":
    raise RuntimeError("This notebook needs reviewed wgns code 1.1.0. Update the attached "
                       "dataset to the reviewed code package and restart the session.")
print("Code loaded from", wgns.__file__, "version", wgns.__version__)
""")

code("""
# 0.3 Restore a prior output version when starting a fresh session
from pathlib import Path
import shutil
import tempfile

OUT_ROOT = "/kaggle/working/wgns_out"
RESTORE_FROM = None  # Exact path to a previous version's wgns_out directory.
out = Path(OUT_ROOT)
out.parent.mkdir(parents=True, exist_ok=True)
if RESTORE_FROM:
    src = Path(RESTORE_FROM).resolve()
    marker = out / ".restored_from"
    if not src.is_dir() or not any(src.iterdir()) or src == out.resolve():
        raise ValueError("RESTORE_FROM must point to a populated prior output directory.")
    if out.exists() and any(out.iterdir()):
        if not marker.is_file() or marker.read_text() != str(src):
            raise RuntimeError("This session already contains results. Select a fresh output "
                               "directory or set RESTORE_FROM=None to keep working in it.")
        print("This output version was already restored.")
    else:
        with tempfile.TemporaryDirectory(dir=out.parent) as temp:
            staged = Path(temp) / "wgns_out"
            shutil.copytree(src, staged)
            (staged / ".restored_from").write_text(str(src))
            if out.exists():
                out.rmdir()  # Empty only
            staged.rename(out)
        print("Restored", src, "to", out)
out.mkdir(parents=True, exist_ok=True)
print("Working outputs:", out)
""")

code("""
# 0.4 Shared settings, saved revisions and formal run helpers
import json
import re
import torch
from wgns.config import RunConfig, MODELS, set_seed

SEED = 0
FORMAL = dict(calib_nsamples=128, calib_seqlen=2048, eval_seqlen=2048, dtype="float16",
              task_batch_size=2)  # Use 1 if the full task evaluation runs out of GPU memory.
PILOT = dict(calib_nsamples=4, calib_seqlen=256)
pin_file = out / "model_revisions.json"
REVISION = json.loads(pin_file.read_text()) if pin_file.exists() else {}

def save_json(path, obj):
    path = Path(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(obj, indent=2))
    temp.replace(path)

def pin_model(key):
    if key not in MODELS:
        raise ValueError(f"Select one of {list(MODELS)}")
    if key not in REVISION:
        from huggingface_hub import HfApi
        from wgns.model_io import get_hf_token
        sha = HfApi().model_info(MODELS[key], revision="main", token=get_hf_token()).sha
        if not sha or not re.fullmatch("[a-f0-9]{40}", sha):
            raise ValueError(f"Could not resolve an exact commit for {MODELS[key]}.")
        REVISION[key] = sha
        save_json(pin_file, REVISION)
    if not re.fullmatch("[a-f0-9]{40}", REVISION[key]):
        raise ValueError("The saved model revision must be a full commit hash.")
    print(MODELS[key], REVISION[key])
    return REVISION[key]

def require_gpu():
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU in Kaggle Settings, restart if prompted, then rerun setup.")

def formal_config(key):
    return RunConfig(model_key=key, revision=pin_model(key), seed=SEED,
                     eval_split="test", out_root=OUT_ROOT, **FORMAL)

def check_pilot_reports():
    for selector in ("count", "wanda_sp"):
        path = out / f"checks_qwen_{selector}_r0.2.json"
        if not path.is_file():
            print(f"Pilot report {path.name} is absent here. Complete B.1–B.8 before interpreting formal results.")
            continue
        rep = json.loads(path.read_text())
        if not rep.get("all_passed") or rep.get("revision") != REVISION.get("qwen"):
            raise RuntimeError(f"Rerun B for the current Qwen revision. Check {path.name}.")

def run_formal(conditions):
    from wgns.run import run_condition
    from wgns.results import is_done
    require_gpu()
    check_pilot_reports()
    ensure_harness()
    for cfg in conditions:
        if is_done(cfg):
            print("Already complete:", cfg.run_name)
            continue
        print("Evaluating", cfg.run_name)
        run_condition(cfg)
        if not is_done(cfg):
            raise RuntimeError(f"Incomplete results for {cfg.run_name}. Inspect its saved outputs.")

set_seed(SEED)
print("Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print("Saved model revisions:", REVISION)
""")

md("""
## A · Sat 21 Nov: toy example, dense Qwen, Llama access
""")

code("""
# A.1 Slide 6-8 toy example on CPU
from wgns.toy_check import run_toy_check
run_toy_check()
""")

code("""
# A.2 Load the pinned base Qwen checkpoint and record it
from wgns.run import load_dense, free_memory
from wgns.model_io import model_record
require_gpu()
qcfg = RunConfig(model_key="qwen", revision=pin_model("qwen"), seed=SEED, out_root=OUT_ROOT)
tok, model = load_dense(qcfg)
record = model_record(model, tok, qcfg.revision)
if record["commit_hash"] and record["commit_hash"] != qcfg.revision:
    raise RuntimeError("Loaded Qwen revision differs from the saved pin.")
save_json(out / "qwen_dense_pilot.json", record)
record
""")

code("""
# A.3 Quick dense validation check on two 2,048-token WikiText-2 windows
import math
from wgns.eval_ppl import perplexity
dense_val = perplexity(model, tok, split="validation", seqlen=2048, max_windows=2)
assert math.isfinite(dense_val["ppl"]) and dense_val["scored_tokens"] == 2 * 2047, dense_val
save_json(out / "qwen_validation_smoke.json", dense_val)
dense_val
""")

code("""
# A.4 Check gated Llama access using its tokenizer and report its pinned revision
from wgns.model_io import load_tokenizer
key = "llama"
try:
    lt = load_tokenizer(MODELS[key], pin_model(key))
    print("Llama tokenizer access OK:", type(lt).__name__, len(lt))
except Exception as exc:
    print("Llama tokenizer check failed:", type(exc).__name__)
    print("Check Internet, model access and the HF_TOKEN secret. Qwen work can continue.")
    print("If Llama remains unavailable, set the formal and robustness model keys to 'tinyllama'.")
    raise
""")

md("""
## B · Sun 22 Nov: pilot calibration, one layer, full checks, timing
""")

code("""
# B.1 Pilot C4 draw: 4 sequences x 256 tokens (saved under OUT_ROOT/calib)
from wgns.calib_data import get_calibration
pilot = RunConfig(model_key="qwen", revision=REVISION["qwen"], seed=SEED, out_root=OUT_ROOT,
                  selector="count", r=0.2, **PILOT)
pilot_ids, pilot_meta = get_calibration(pilot, tok)
print(pilot_ids.shape, pilot_meta["samples"][:2])
""")

code("""
# B.2 Dense activation norms at every down_proj input (FP32 sums)
from wgns.activations import get_dense_norms
pilot_norms = get_dense_norms(pilot, model, pilot_ids)
print(len(pilot_norms), "layers; layer 0 width", pilot_norms[0].numel())
""")

code("""
# B.3 Selectors on layer 0 only (no pruning yet)
from wgns.pruning import plan_layer
W0 = model.model.layers[0].mlp.down_proj.weight
picks = {}
for sel in ["count", "wanda_sp", "rownorm"]:
    kept, removed, stats = plan_layer(W0, pilot_norms[0], sel, r=0.2, q=0.2)
    picks[sel] = set(removed.tolist())
    print(f"{sel:9s} kept {len(kept)} removed {len(removed)} first {removed[:6].tolist()}")
print("count vs wanda_sp shared removals:", len(picks["count"] & picks["wanda_sp"]))
""")

code("""
# B.4 Free the FP16 model and load FP32 for tight numerical checks
from wgns.model_io import load_model
del W0, model
free_memory()
model32 = load_model(MODELS["qwen"], REVISION["qwen"], dtype="float32")
check_ids = pilot_ids[:2, :128]
TOL = 1e-3   # record this tolerance in the report
""")

code("""
# B.5 Prune ONE layer (layer 0) and compare with the dense model zeroing those neurons
from wgns.verify import single_layer_check
one = single_layer_check(model32, 0, pilot_norms[0], "count", 0.2, 0.2, check_ids, tol=TOL)
print(one)
assert one["passed"] and one["survivors_exact"], "Inspect the one-layer check before continuing."
""")

code("""
# B.6 Reload, then run the three checks on every MLP at r = 0.2 (count, q = r)
import json
from wgns.verify import run_checks, print_report
del model32; free_memory()
model32 = load_model(MODELS["qwen"], REVISION["qwen"], dtype="float32")
rep = run_checks(model32, tok, pilot_norms, "count", 0.2, 0.2, check_ids,
                 tmp_dir=f"{OUT_ROOT}/tmp_check", tol=TOL)
print_report(rep)
rep["revision"] = REVISION["qwen"]
save_json(out / "checks_qwen_count_r0.2.json", rep)
assert rep["all_passed"], "Inspect the failed check before continuing."
""")

code("""
# B.7 Qwen shape check at 20%
assert rep["width_before"] == 4864, rep["width_before"]
assert rep["width_before"] - rep["width_after"] == 972
assert rep["width_after"] == 3892
assert rep["mlp_param_loss"] == 62_705_664, rep["mlp_param_loss"]
print("Qwen shape check passed")
""")

code("""
# B.8 Same checks for wanda_sp (fresh FP32 model)
del model32; free_memory()
model32 = load_model(MODELS["qwen"], REVISION["qwen"], dtype="float32")
rep_w = run_checks(model32, tok, pilot_norms, "wanda_sp", 0.2, None, check_ids,
                   tmp_dir=f"{OUT_ROOT}/tmp_check", tol=TOL)
print_report(rep_w)
rep_w["revision"] = REVISION["qwen"]
save_json(out / "checks_qwen_wanda_sp_r0.2.json", rep_w)
assert rep_w["all_passed"], "Inspect the failed check before continuing."
del model32; free_memory()
""")

code("""
# B.9 Time a limited evaluation to size the remaining jobs (not logged as a result)
from wgns.run import run_condition
check_pilot_reports()
ensure_harness()
timing_cfg = RunConfig(model_key="qwen", revision=REVISION["qwen"], seed=SEED, out_root=OUT_ROOT,
                       selector="count", r=0.2, eval_split="validation", eval_max_windows=10,
                       notes="timing pilot", **PILOT)
t_row = run_condition(timing_cfg, task_limit=100, log_row=False)
t_row["timings_s"]
""")

md("""
## C · Formal primary runs

From a new session, attach the verified pilot outputs and run section 0, then C.1–C.3. Use the same saved revisions and Full WikiText-2 test plus all seven zero-shot tasks. Start with Llama dense and 20%. Use the same grid on Qwen. T4 timings depend on the assigned accelerator. Record the timings in your results.
""")

code("""
# C.1 Create the seven primary conditions for one model
from wgns.run import primary_grid
from wgns.results import is_done
MODEL_KEY = "llama"  # Next: "qwen"; use "tinyllama" if Llama access is unavailable.
base = formal_config(MODEL_KEY)
grid = primary_grid(base)
for c in grid:
    print(("done  " if is_done(c) else "todo  ") + c.run_name)
""")

code("""
# C.2 Run the selected ratios. An exception stops this cell at the failed condition.
RUN_RATIOS = {0.0, 0.2}  # Then {0.3, 0.5}
run_formal([c for c in grid if c.r in RUN_RATIOS])
""")

code("""
# C.3 Results so far
from wgns.results import results_table
results_table(OUT_ROOT)
""")

md("""
## D · Wed 25 Nov: row-normalized selector at the same ratios
""")

code("""
# D.1 Run C.1 first for your selected model, then run the three row-normalized conditions.
rn_grid = primary_grid(base, selectors=("rownorm",))[1:]
run_formal(rn_grid)
""")

md("""
## E · Robustness at one declared model and 30% removal

From a fresh session, run section 0 then E.1. Choose the model explicitly. E.1 compares selection overlap across calibration draws; E.2 varies the row threshold; E.3 evaluates progressively pruned activations. The two plans for the second draw in E.1 are used for selection stability only.
""")

code("""
# E.1 Save per-layer overlap and its summary for two independent C4 draws.
from dataclasses import replace
from wgns.diagnostics import removed_overlap, summarize_overlap
from wgns.run import plan_only

ROBUSTNESS_MODEL = "llama"  # Set to "tinyllama" if that was your primary fallback.
require_gpu()
check_pilot_reports()
rb = replace(formal_config(ROBUSTNESS_MODEL), r=0.30)
overlap = {}
for sel in ("count", "wanda_sp"):
    p0 = plan_only(replace(rb, selector=sel, calib_draw=0))
    p1 = plan_only(replace(rb, selector=sel, calib_draw=1))
    values = removed_overlap(p0["removed"], p1["removed"])
    overlap[sel] = {"per_layer": values, "summary": summarize_overlap(values)}
save_json(out / f"overlap_{ROBUSTNESS_MODEL}_r0.30.json", overlap)
{sel: value["summary"] for sel, value in overlap.items()}
""")

code("""
# E.2 q=0.30 is the existing count run. Evaluate the two alternative thresholds.
run_formal([replace(rb, selector="count", q=q, calib_draw=0) for q in (0.20, 0.50)])
""")

code("""
# E.3 Progressive calibration for both primary selectors
run_formal([replace(rb, selector=sel, calib_mode="progressive")
            for sel in ("count", "wanda_sp")])
""")

md("""
## F · Diagnostics and tables
""")

code("""
# F.1 Export lost high-scoring connections for both selectors on one named model.
from dataclasses import replace
import pandas as pd
from wgns.pruning import load_plan
from wgns.diagnostics import layer_stats_table
DIAGNOSTIC_MODEL = "llama"  # Choose "tinyllama" for fallback; repeat for "qwen" if desired.
diag_cfg = formal_config(DIAGNOSTIC_MODEL)
rows = []
for sel in ("count", "wanda_sp"):
    cfg = replace(diag_cfg, selector=sel, r=0.3)
    if not (cfg.run_dir / "plan.pt").is_file():
        raise FileNotFoundError(f"Complete or restore {cfg.run_name} first.")
    rows.append(layer_stats_table(load_plan(cfg.run_dir)))
diagnostics = pd.concat(rows)
diagnostics.insert(0, "model", DIAGNOSTIC_MODEL)
diagnostics.to_csv(out / f"lost_scores_{DIAGNOSTIC_MODEL}_r0.30.csv")
diagnostics
""")

code("""
# F.2 Final table and CSV export
from wgns.results import results_table
df = results_table(OUT_ROOT, formal_only=True)
df.to_csv(f"{OUT_ROOT}/results_table.csv", index=False)
df
""")


def build(path):
    nb = {"cells": [], "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                   "language": "python"},
                                    "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    for i, (kind, src) in enumerate(CELLS):
        lines = src.splitlines(keepends=True)
        cell = {"cell_type": kind, "id": f"c{i:03d}", "metadata": {}, "source": lines}
        if kind == "code":
            cell.update(outputs=[], execution_count=None)
        nb["cells"].append(cell)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(nb, indent=1))
    print(f"wrote {path} ({len(CELLS)} cells)")


if __name__ == "__main__":
    build(Path(__file__).resolve().parents[1] / "notebooks" / "wgns_kaggle.ipynb")
