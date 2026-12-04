# Artifact provenance

The experimental evidence in this repository was supplied by the project author. This publication update organizes and checks those artifacts; it does not add experimental measurements. New prose, plots, verification code, and summaries are derived work, and are distinguished below from the supplied evidence.

## Supplied sources

| Source | Content | SHA-256 |
|---|---|---|
| `COE749_github_repo_final.zip` | 258 files: implementation, tests, executed notebooks, six CSVs, and raw non-FLAP records | `320f9386db3e77de6740bc754ecbe0030a8168b706da438ced6714b423fc761b` |
| [`artifacts/wgns_d1_20runs.zip`](../artifacts/wgns_d1_20runs.zip) | Earlier author-supplied 20-run checkpoint archive, retained verbatim; 267 file members including one empty transient lock | `dcbb88bc9dbbac53b4e87afcfa6eefc5a1fd52641b8829919fac0ef1771fe507` |

The first archive is expanded into the repository rather than duplicated as a second ZIP. [`artifacts/source_manifest.json`](../artifacts/source_manifest.json) lists the original path, byte size, and SHA-256 of every one of its 258 files, plus the source ZIP's checksum and size. This is a source manifest: entries describe the supplied bytes, not the final bytes of intentionally edited files.

Only three paths from that ZIP are intentionally modified:

- `README.md`: revised navigation, evidence limits, validation instructions, and test count.
- `wgns/config.py`: register `qwen3b` directly, so loading a saved 3B configuration works without a notebook first modifying the model registry. The executed notebooks already supplied this mapping.
- `tests/test_eval_and_run.py`: add one configuration round-trip regression check for that correction.

All other supplied paths, including all six original CSVs and all three notebooks, retain their original bytes. No raw score, calibration tensor, pruning plan, recorded environment, or notebook output is rewritten.

## Evidence and derived artifacts

| Artifact | Origin and interpretation |
|---|---|
| `results/COE749_results_26_runs.csv` | Supplied summary of 20 non-FLAP conditions and six FLAP conditions; each row retains its `metric_source`. |
| `results/raw/results.jsonl` and `results/raw/runs/` | Supplied full-precision journal, configurations, model records, PPL records, and 140 harness outputs for the 20 non-FLAP conditions. |
| `notebooks/flap-runs.ipynb` and `results/FLAP_results_recovered.csv` | Supplied executed notebook and recovered six-row table. FLAP PPL has three printed decimals; task accuracy and mean have four. These printed values are not full-precision raw records. |
| `results/lost_scores_all_plans.csv`, `results/lost_scores_qwen_r0.30.csv`, `results/selector_overlap.csv` | Supplied derived diagnostics. Stored plan statistics match all 540 full-table rows; overlaps were recomputed from the saved neuron indices for all 180 overlap rows. |
| `results/task_standard_errors.csv` | Supplied 208-row uncertainty table, preserved unchanged, including two incorrect descriptive Boolean flags. All its numeric fields remain valid to supplied precision. |
| `results/derived/task_standard_errors_corrected.csv` | New derived copy changing only those two Boolean flags. No numerical measurement changes. |
| `results/derived/task_standard_errors_corrections.json` | Source checksum, exact affected rows, formula, and before/after values for the correction. |
| Paper, figures, and tables | New writing and visualizations derived from the supplied measurements, implementations, and inspected literature. They do not represent additional runs. |
| `tools/verify_artifacts.py`, `tools/restore_checkpoint.py`, and these documents | New verification, safe restoration, and documentation work. |

The two corrected flags are `within_2se_of_chance` for ARC-Challenge at 50% MLP-width removal on Qwen2.5-0.5B, for `rownorm` and `flap_wifv`. Both change from `True` to `False` because the absolute distance from the supplied nominal 0.25 baseline exceeds two reported standard errors. This is a descriptive calculation, not a paired significance test or proof of random guessing.

## Recovered checkpoint archive

The archive contains the original 18 formal pruning plans, one pilot plan, three calibration-token tensors, three dense activation-norm tensors, and the associated records. It contains no pruned model weights and no FLAP plan/raw-result folders. Both formal calibration tensors are `int64 [128, 2048]`; their raw contiguous token-byte SHA-256 is `916b5909b4e5803ff32eaf6f2260783d6adddfbde509bff58ebe3467b0a8017a`. This tensor-byte checksum differs from the checksum of each serialized `.pt` file.

The archive was checked for unsafe member paths, symlinks, common embedded credential patterns, and private home-directory paths before inclusion; none were found. Its public C4 source URLs and ordinary Kaggle runtime paths are experimental metadata. The original empty `results.lock` remains inside the verbatim archive but is omitted by the restoration helper. Original handoff prompts and background-paper files are not included in this repository update.

## Limits

Consistency checks establish agreement among the supplied artifacts. They do not independently certify the historical execution environment or recover unprinted FLAP precision. Six FLAP raw run folders, full-precision records, plans, and environment files remain unavailable. There is one calibration seed/draw, no executed resampling or independent-threshold/progressive-calibration ablation, and no controlled inference speed or peak-memory benchmark. See [the consistency audit](CONSISTENCY_AUDIT.md) and [reproduction instructions](REPRODUCIBILITY.md).
