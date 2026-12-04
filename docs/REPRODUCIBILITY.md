# Reproducing and verifying the study

The repository supports offline evidence checks and rerunning the supplied experiment code. These are different operations: the checks below do not download a language model or generate new experimental scores.

## 1. Verify the supplied evidence

From the repository root, with Python 3.10 or later:

```bash
python tools/verify_artifacts.py
```

The standard-library check verifies the source manifest and archive checksum, all 26 summary conditions against their raw or printed evidence, task metrics, PPL, widths, and notebook syntax. It also verifies the separate two-flag correction while preserving the original CSV. Source files intentionally changed in this update are listed explicitly in the manifest.

The optional checkpoint check requires PyTorch. It validates stored plan statistics, removed-neuron set overlaps, and calibration tensors without loading Qwen weights:

```bash
python tools/verify_artifacts.py --checkpoint artifacts/wgns_d1_20runs.zip
```

## 2. Run CPU implementation checks

The full historical environment is listed in `requirements.txt`. For lightweight CPU checks, create a clean virtual environment and install the model/test dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install transformers==5.20.2 pandas==3.1.2 pytest==9.2.0
python -m pytest tests -q
```

The audited suite passes **28 tests** on Python 3.12.16, torch 2.11.0+cpu, and Transformers 5.20.2. Twenty-seven tests were supplied; one new test covers saved Qwen3B configuration resolution. Tests use tiny randomly initialized Llama/Qwen models and do not produce research results.

The unchanged FLAP notebook's D.2a and D.2b cells also pass their tiny-model CPU validation at 20%, 30%, and 50% removal. Running those two cells alone validates moments, singleton deletion ranking, bias-compensated linear equivalence, dimensions, and finite logits. It does not run the six large-model FLAP conditions.

## 3. Restore the original plans and calibration data

```bash
python tools/restore_checkpoint.py --destination /tmp/coe749-replay
```

The helper verifies the archive SHA-256, rejects unsafe members, refuses to overwrite an existing `wgns_out/`, and creates `/tmp/coe749-replay/wgns_out/` with 266 files. It skips the one empty transient `.lock` file; do not commit or restore runtime locks. The archive itself remains unchanged. On Kaggle, choose `/kaggle/working` as the destination only when `/kaggle/working/wgns_out` does not already exist.

The recovered output has 18 formal plans, one pilot plan, saved calibration tokens and activation norms, and the 20 non-FLAP records. Pruned model weights are not included. A pruned uncompensated model can be rebuilt from the pinned dense checkpoint and its plan with `wgns.pruning.apply_plan`. FLAP plans and full-precision raw outputs are absent; they must be recomputed if needed.

## 4. Reproduce the experimental protocol

The historical non-FLAP run records identify Python 3.13.16, torch 2.11.0+cu130, Transformers 5.20.2, Datasets 4.8.5, Accelerate 1.15.0, and lm-eval 0.4.13 on one Tesla T4. Weights and forward passes use FP16; calibration statistics use FP32. Install a PyTorch build compatible with the execution hardware. The CPU audit above is not a recreation of that CUDA environment. The six FLAP conditions reuse the same evaluator code, but their missing environment JSON files prevent independently checking that all library versions match the non-FLAP cohort.

Pinned sources:

| Source | Revision |
|---|---|
| `Qwen/Qwen2.5-0.5B` | `060db6499f32faf8b98477b0a26969ef7d8b9987` |
| `Qwen/Qwen2.5-3B` | `3aab1f1954e9cc14eb9509a215f9e5ca08227a9b` |
| `allenai/c4`, `en/c4-train.00000-of-01024.json.gz` | `aa4cb21bdc20c67bec1d96093b307ff3ccc3db08` |
| `Salesforce/wikitext`, `wikitext-2-raw-v1` | `b08601e04326c79dfdd32d625aee71d232d685c3` |

The seven task datasets are identified in their saved harness configurations but are not individually pinned to immutable dataset commits. Preserve the saved model-revision file. Notebook setup otherwise resolves the current model `main` revision, which may differ from the paper.

For Kaggle:

1. Attach a dataset containing the repository's `wgns/` folder. Alternatively use a `wgns-code*.zip` with `wgns/__init__.py` at its ZIP root; the original repository ZIP has an outer folder and does not meet this alternative layout without repackaging.
2. Open `notebooks/main-runs.ipynb`, enable Internet, and select a GPU. The two Qwen checkpoints are public. The optional Llama check needs gated-model access and is not part of the reported study.
3. Run setup cells 0.1-0.4. For a fresh output directory set `RESTORE_FROM = None`. To reuse the recovered files, either restore to the working location first and set `RESTORE_FROM = None`, or attach the restored output and set `RESTORE_FROM` to its exact `wgns_out` path. Avoid overwriting an active run folder.
4. Copy `results/raw/model_revisions.json` into the chosen `wgns_out/` before cell 0.4 if starting without the recovered archive. Formal settings are 128 calibration windows of 2048 tokens, evaluation length 2048, seed 0, FP16, and task batch size 2.
5. A/B contain toy, dense, and structural checks. C runs dense, Count, and Wanda-sp for the model selected by `MODEL_KEY`. D.1 runs row-normalized Wanda. Repeat with `qwen` and `qwen3b` for 20 non-FLAP conditions. F builds diagnostics/tables. E.1-E.3 were not executed for the paper.
6. For FLAP use `notebooks/flap-runs.ipynb`, restore the original formal calibration tokens and revisions, then run setup and D.2a-D.2d. D.2d selects both models and rates 0.20, 0.30, 0.50. Each rate starts with a fresh dense checkpoint. This computes new measurements; do not overwrite the supplied recovered table or label new values as historical results.
7. Save a notebook version with output files before ending the session. Retain new FLAP raw folders, plans, calibration hashes, and environment records if rerunning; these are missing from the historical supplied FLAP output.

Cache identities include library versions. Running with a changed environment intentionally uses different output/cache names. Do not rename caches to force reuse across incompatible identities. The FLAP notebook locates the saved calibration draw by its metadata and tensor hash.

## Evaluation and interpretation

WikiText-2 raw test lines are joined with `\n\n`, tokenized without special tokens, and split into non-overlapping 2048-token windows. The 70-token incomplete tail is dropped; 146 windows produce 298862 scored next-token targets. PPL is the exponential of the token-weighted aggregate negative log likelihood.

| Task | Primary metric | Split | Examples |
|---|---|---|---:|
| BoolQ | accuracy | validation | 3270 |
| PIQA | normalized accuracy | validation | 1838 |
| HellaSwag | normalized accuracy | validation | 10042 |
| WinoGrande | accuracy | validation | 1267 |
| ARC-Easy | normalized accuracy | test | 2376 |
| ARC-Challenge | normalized accuracy | test | 1172 |
| OpenBookQA | normalized accuracy | test | 500 |

All tasks are zero-shot, evaluated without a task limit, and averaged with equal task weight. The removal ratio is the fraction of intermediate MLP channels removed per layer, not the fraction of all model parameters. Count uses `q=r`; all three uncompensated selectors share calibration, layer scope, floor rounding, and stable tie handling. FLAP changes both the score and mean-output bias compensation, so it is a practical comparator rather than an isolated scoring ablation.

Recorded evaluation-stage time is 1445.0-1495.2 seconds per non-FLAP 0.5B condition and 2358.2-3710.8 seconds per 3B condition. This excludes loading and pruning; some pruning stages reuse cached plans. These timings do not establish inference speedup, throughput, peak-memory improvement, or cold-start pruning cost.
