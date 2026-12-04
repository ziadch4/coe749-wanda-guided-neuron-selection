# Reproducing and verifying the study

The paper's historical snapshot is [tag v1.0](https://github.com/ziadch4/coe749-wanda-guided-neuron-selection/tree/v1.0). Its archived paper and figure-generation sources remain at that tag. This guide and `tools/run_reproduction.py` provide a corrected fresh-run route while preserving the supplied notebooks and experimental measurements.

## 1. Inspect the published evidence

From the repository root, using Python 3.10 or later:

```bash
python tools/verify_artifacts.py
python tools/run_reproduction.py --check
```

These checks do not download models or generate scores. The first compares the published summaries with the supplied raw records and printed FLAP evidence. The second checks the original checkpoint archive, model pins, calibration metadata, structural pilot reports and FLAP source cells, then lists the complete evaluation grid.

With PyTorch installed, inspect the saved plans and calibration tensors as well:

```bash
python tools/verify_artifacts.py --checkpoint artifacts/wgns_d1_20runs.zip
```

To unpack the historical outputs for inspection:

```bash
python tools/restore_checkpoint.py --destination /tmp/coe749-historical
```

The helper verifies the archive checksum, refuses to overwrite an existing `wgns_out/`, and omits the empty transient lock. These are historical outputs. Running the original notebook against this completed output can skip completed conditions or reuse evaluation caches; that is not a fresh replication.

## 2. Prepare the runtime and CPU checks

Use a CUDA GPU for the formal FP16 evaluations; the recorded non-FLAP runs used one Tesla T4. Install a PyTorch build compatible with the hardware, then the project dependencies. `requirements.txt` records the main historical package versions; it is not a complete environment lock.

```bash
python -m pip install -r requirements.txt pandas
python -m pip install 'lm-eval[hf]==0.4.13'
python -m pytest tests -q
```

The CPU tests exercise tiny models, selector ties, pruning dimensions and evaluation behavior. They produce no paper results. The fresh-run helper also executes the original toy selector checks and FLAP D.2b tiny-model validation before any large-model evaluations. It checks that the archived Qwen structural pilot reports passed for the pinned checkpoint. Those historical reports are not presented as newly repeated full-model pilots. If changing the pruning implementation, rerun the original notebook B.1–B.8 structural checks before interpreting new experiments.

The historical non-FLAP records identify Python 3.13.16, PyTorch 2.11.0+cu130, Transformers 5.20.2, Datasets 4.8.5, Accelerate 1.15.0 and lm-eval 0.4.13. Fresh outputs record their actual environment separately. Different environments need a new output directory and may give different results.

## 3. Run the complete 26-condition protocol

Choose a **new output directory outside the repository**:

```bash
python tools/run_reproduction.py --output /tmp/coe749-new-run
```

**Status:** only the `--check` mode of `run_reproduction.py` has been run so far, and it passes. The full GPU run path has not yet been executed end to end, so a first fresh run also tests this helper. A useful first comparison is the 0.5B dense perplexity, recorded as 13.070.

The helper evaluates each model's dense reference and Count, Wanda-sp, row-normalized Wanda and FLAP at 20%, 30% and 50% MLP-width removal: 13 conditions per model, 26 in total. It uses the preserved FLAP notebook D.2a–D.2c definitions, including the tiny-model checks, instead of maintaining a second FLAP implementation.

Only the original model pins and two formal calibration token tensors with their sampling records are imported from `artifacts/wgns_d1_20runs.zip`. Their metadata, tensor shapes, dtypes and token hashes are checked. The raw token inputs are deliberately imported into the current environment's calibration identity; historical activation norms, pruning plans, result journals and evaluation caches are **not** copied or renamed. Activation statistics, pruning plans and evaluations are recomputed, and new raw outputs are saved under the chosen directory. The helper never writes to the published results.

For shorter sessions, select a model or group:

```bash
python tools/run_reproduction.py --output /tmp/coe749-new-run --models qwen --group non-flap
python tools/run_reproduction.py --output /tmp/coe749-new-run --resume --models qwen --group flap
python tools/run_reproduction.py --output /tmp/coe749-new-run --resume --models qwen3b
```

Use the first command only for a new directory. After a partial or interrupted run, `--resume` continues this helper's own outputs and checks that the inputs, implementation and recorded runtime match. It cannot resume a restored historical output directory. Changed source code or package versions require a new directory. `reproduction_results.csv` summarizes completed new conditions; retain the entire output directory, including `reproduction_manifest.json`, `results.jsonl`, `runs/` and `calib/`.

### Kaggle

Enable Internet and select a GPU. Attach a dataset containing the **whole repository**, including `wgns/`, `tools/`, `notebooks/`, `artifacts/` and `results/raw/model_revisions.json`. In a notebook cell, change directory to the exact attached repository root, install the dependencies, then invoke the helper. Replace the example input path with the path shown in Kaggle's input panel:

```python
%cd /kaggle/input/my-coe749-repository/coe749-wanda-guided-neuron-selection
%pip install -r requirements.txt pandas 'lm-eval[hf]==0.4.13'
```

Restart the kernel if required after changing installed packages, return to that repository directory, and run:

```python
!python -m pytest tests -q
!python tools/run_reproduction.py --output /kaggle/working/coe749-new-run --models qwen
```

Later, in the same environment, use `--resume --models qwen3b` for the other model. Save a notebook version **with output files** before ending the session. For a new session, copy that new-run output directory to a writable location and pass its location with `--resume`. Resume is rejected if the runtime or implementation changed; start a separate run in that case. The two Qwen checkpoints are public, and the study does not require gated Llama access.

## 4. Pinned protocol and interpretation

| Source | Recorded revision |
|---|---|
| `Qwen/Qwen2.5-0.5B` | `060db6499f32faf8b98477b0a26969ef7d8b9987` |
| `Qwen/Qwen2.5-3B` | `3aab1f1954e9cc14eb9509a215f9e5ca08227a9b` |
| `allenai/c4`, `en/c4-train.00000-of-01024.json.gz` | `aa4cb21bdc20c67bec1d96093b307ff3ccc3db08` |
| `Salesforce/wikitext`, `wikitext-2-raw-v1` | `b08601e04326c79dfdd32d625aee71d232d685c3` |

Calibration uses the saved 128 sequences of 2,048 tokens, seed 0, draw 0, with dense-model statistics. Formal evaluation uses FP16 model weights, WikiText-2 raw test windows of 2,048 tokens and task batch size 2. WikiText lines are joined with two newlines, tokenized without special tokens, and the incomplete tail is dropped. The saved runs score 298,862 next-token targets in 146 windows.

| Task | Primary metric | Split | Recorded examples |
|---|---|---|---:|
| BoolQ | accuracy | validation | 3,270 |
| PIQA | normalized accuracy | validation | 1,838 |
| HellaSwag | normalized accuracy | validation | 10,042 |
| WinoGrande | accuracy | validation | 1,267 |
| ARC-Easy | normalized accuracy | test | 2,376 |
| ARC-Challenge | normalized accuracy | test | 1,172 |
| OpenBookQA | normalized accuracy | test | 500 |

All seven tasks are zero-shot, unlimited and equally weighted in the mean. Their saved harness configurations identify the datasets, but do not pin each dataset to an immutable revision. This and runtime differences limit guarantees of bit-identical repetition.

The removal ratio describes each layer's MLP width, not the whole-model parameter count. Count uses `q=r`; the three uncompensated selectors share calibration, layer scope, floor rounding and stable ties. FLAP changes both scoring and mean-output bias compensation. It is the paper's uniform MLP-only adaptation, not the original full adaptive attention-and-MLP pipeline.

## 5. Historical notebook and evidence boundaries

- The original `main-runs.ipynb` is preserved verbatim. Its primary execution cell filters `RUN_RATIOS` to `{0.3, 0.5}` and therefore does not run dense or 20% Count/Wanda-sp conditions on a fresh output. The new helper explicitly schedules the complete grid. If manually running a copy of the historical notebook instead, use `run_formal(grid)` for section C for each model and run D.1 for row-normalized Wanda.
- The main notebook preserves setup, summary and diagnostic outputs; its saved formal C/D cells are not a complete execution transcript. The journal and raw records provide the non-FLAP measurements.
- Historical main-notebook F.1 exports only the named 0.5B/30% diagnostic subset. The supplied full diagnostic and overlap CSVs are available separately and checked against the stored plans by `verify_artifacts.py --checkpoint`; do not describe F.1 as regenerating every published diagnostic table.
- The original six FLAP conditions are documented by printed notebook metrics. New runs do not recover their missing precision or become historical measurements. Preserve all new raw outputs and environment records.
- Pruned model checkpoints and per-example task predictions are not included. The helper follows the original evaluator's `log_samples=False` behavior. E.1–E.3 resampling, independent-threshold and progressive-calibration experiments were not executed for the paper.
- Offline consistency checks and CPU tests are not fresh GPU replication. Evaluation-stage duration is not a controlled inference-speed or peak-memory benchmark.

For the paper sources and figures, use `paper/` at the linked `v1.0` snapshot. Its build script requires pandas, matplotlib, python-docx and Pandoc; PDF export additionally requires a compatible Word/PDF renderer such as LibreOffice.
