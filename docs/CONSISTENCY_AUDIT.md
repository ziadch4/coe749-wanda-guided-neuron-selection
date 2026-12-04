# Consistency audit

Audit date: 2026-12-04. This audit checks the supplied implementation and experimental evidence against one another. No full language-model experiment was rerun and no new experimental measurement was added.

## Verified evidence

| Check | Result |
|---|---|
| Current source ZIP | All 258 paths inventoried with original SHA-256 and byte size; only three documented code/README paths intentionally edited. |
| Main results | All 26 conditions present: two dense references plus four selectors at three removal rates for each of two models. |
| Non-FLAP evidence | All 20 summary rows agree with the journal, 20 PPL records, and 140 primary task metrics in harness JSON. |
| FLAP evidence | All six rows agree with executed notebook outputs at printed precision: PPL three decimals, task metrics/mean four decimals. |
| PPL protocol | 146 windows, 2048 tokens per window, 298862 scored targets; `ppl = exp(mean_nll)` in every non-FLAP record. |
| Diagnostic exports | All 540 layer-statistic rows match the 18 original formal plans; the 48-row subset matches the full export. |
| Selector overlap | All 180 rows recomputed from saved removal indices agree to the exported six decimals. This is cross-selector overlap, not cross-draw stability. |
| Plan partitions | Kept/removed indices are sorted, disjoint, correctly sized, and cover the original width. |
| Calibration tensors | Both formal tensors have shape `[128, 2048]`, dtype int64, and identical token-byte hashes. |
| Original CPU tests | 27 passed. |
| Revised CPU tests | 28 passed, including one saved-Qwen3B-config regression. |
| FLAP CPU validation | Original D.2a/D.2b checks rerun successfully at 20%, 30%, and 50%. |

The independent CPU validation environment was Python 3.12.16, torch 2.11.0+cpu, Transformers 5.20.2, pytest 9.2.0, and pandas 3.1.2. The recorded GPU experiment environment is documented separately in [REPRODUCIBILITY.md](REPRODUCIBILITY.md). The [saved verification report](artifact_verification.json) records 11218 checks with zero errors, including checkpoint validation. Archive restoration was also checked byte-for-byte for all 266 non-lock files.

## Corrections

The package lacked the `qwen3b` model registry entry that the executed notebooks added dynamically. Registering it directly fixes standalone loading of saved 3B configurations. It does not alter historical notebook execution, method definitions, or scores. The new regression confirms config save/load preserves the correct Qwen model ID.

Two descriptive flags in the supplied uncertainty CSV were incorrect: ARC-Challenge on 0.5B at 50% removal for `rownorm` and `flap_wifv` was marked within two standard errors of the nominal 0.25 baseline. Both lie farther away. The original CSV remains unchanged; a separate derived copy changes only these two Boolean values to `False`, with a source-hash correction record. All numerical accuracies, sample counts, and standard errors were retained.

The README's old 21-test statement counted fewer than the collected cases; there were 27 supplied cases and there are now 28. Its timing description is clarified as evaluation-stage elapsed time.

## Conclusions supported by the measurements

| Model | Removal | Count PPL | Wanda-sp PPL | Count PPL relative change | Count minus Wanda-sp mean |
|---|---:|---:|---:|---:|---:|
| 0.5B | 20% | 20.373 | 19.748 | +3.166% | -0.215 pp |
| 0.5B | 30% | 27.158 | 26.078 | +4.141% | -0.683 pp |
| 0.5B | 50% | 67.561 | 56.401 | +19.786% | -0.174 pp |
| 3B | 20% | 12.717 | 12.954 | -1.829% | +0.381 pp |
| 3B | 30% | 16.524 | 16.961 | -2.575% | +0.094 pp |
| 3B | 50% | 29.326 | 30.542 | -3.980% | -0.088 pp |

Negative relative PPL change favors Count; positive task-mean difference favors Count. Count improves 3B PPL at all three budgets but worsens 0.5B PPL at all three. Its 3B task-mean advantage reverses at 50%. A general claim that Count outperforms Wanda-sp is unsupported.

The FLAP adaptation has the lowest PPL and highest task mean at all three 3B budgets. On 0.5B, different methods lead different metrics/budgets. At 50%, FLAP's printed task mean exceeds row-normalized Wanda by only 0.061 percentage points while its PPL is worse. Small task-mean differences are descriptive; no paired significance test was performed.

Count discards a larger fraction of the top 0.1% Wanda-score entries than Wanda-sp in 160 of 180 paired layers and ties in 20. The denominator is the layer's top-score subset. This is a diagnostic observation, not proof that those deletions caused downstream accuracy loss. Likewise, Wanda-sp minimizes its own summed-score objective by construction; smaller lost score mass is not independent evidence of superior language-model behavior.

## Validation and claim boundaries

- The supplied full-model structural reports cover 0.5B Count and Wanda-sp at 20% in FP32, not every formal run. Both pass at maximum absolute logit tolerance 0.001; observed errors are 0.0001168251 and 0.0001959205. Surviving weights, zero-removal behavior, shape/parameter updates, and checkpoint reload checks pass.
- The FLAP CPU check uses a tiny random two-layer model. It validates sample moments, singleton-deletion ranking, mean-compensated linear output, width, and finite logits. It does not validate full-scale accuracy or reload of a saved FLAP checkpoint.
- Original FLAP allocation/attention behavior is not reproduced: this implementation is uniform, MLP-only, uses dense calibration, and adds mean-output bias compensation. There is no compensation-off ablation.
- No FLAP raw run folders, full-precision metrics, plans, or environment files survive in the supplied sources. The recovered archive contains non-FLAP plans and calibration tensors, resolving their earlier absence from the repository ZIP. No pruned model weights are supplied.
- One calibration seed/draw was used. Unexecuted notebook robustness cells are not results. Standard errors estimate finite task-sample uncertainty and do not describe calibration/seed variation or paired model differences.
- MLP-width removal differs from total-model parameter removal. At nominal 50% width removal, the uncompensated models remove 31.758% of 0.5B total parameters and 39.450% of 3B total parameters. FLAP additionally creates 21504 or 73728 bias parameters, calculated from architecture and code rather than measured from missing FLAP model records.
- Runtime records are evaluation-stage observations, not controlled inference latency, throughput, speedup, or peak-memory measurements. Some plan/calibration stages were cached.

Run [`tools/verify_artifacts.py`](../tools/verify_artifacts.py) for repeatable evidence checks. See [PROVENANCE.md](PROVENANCE.md) for original hashes, preserved sources, and derived work.
