# From Unstructured to Structured Pruning: Evaluating Wanda-Guided Neuron Selection in Language Models {.unnumbered}

**Mohamad Ziad Chatila**  
Department of Electrical and Computer Engineering, Lebanese American University  
COE749 Advanced Large Language Models, Fall 2026; Dr. Samer Saab Jr.

## Abstract {.unnumbered}

When a fixed fraction of MLP neurons must be removed, does the frequency with which Wanda would prune their outgoing connections provide a useful selection rule? This study evaluates a Count rule against continuous Wanda-sp and row-normalized scores and reimplements FLAP's WIFV channel scoring with mean-output bias compensation for Qwen2.5. The experiment covers Qwen2.5-0.5B and Qwen2.5-3B, uniform 20%, 30%, and 50% MLP-width removal, and dense references: 26 conditions evaluated by WikiText-2 test perplexity and seven zero-shot tasks. All selectors use one fixed C4 calibration draw; attention remains dense and no fine-tuning is performed. At 50% removal, Count has 19.79% higher perplexity than Wanda-sp on 0.5B, but 3.98% lower perplexity on 3B. The corresponding task-mean differences are -0.17 and -0.09 percentage points. The MLP-only FLAP adaptation has the lowest perplexity among pruned 3B models at every budget, reaching 27.627 perplexity and 46.98% mean accuracy at 50%. Its task-mean leads remain below two approximate unpaired standard errors. Count discards more high-scoring connections than Wanda-sp at both scales, so that diagnostic does not alone explain the reversal in perplexity rankings. Counting is a viable but checkpoint-dependent selection heuristic; single-draw observations do not establish general superiority or statistical significance.

## 1. Introduction

Structured pruning must decide which entire computational units can be removed. An unstructured weight score answers a narrower question: which individual connections appear inexpensive to delete? A neuron can receive many weak-connection votes while still supplying a few strong outgoing connections. Translating connection-level evidence into a neuron-level decision therefore changes the unit of selection and the information retained by the score.

Wanda combines weight magnitude with input activation norms and compares connection scores within output rows [1]. This project asks: **at an equal per-layer MLP-width budget, is the number of Wanda-pruned outgoing connections a useful criterion for removing a whole neuron?** Count retains row-wise rankings but turns magnitudes into binary votes. Wanda-sp retains magnitudes through a column sum [2]. A row-normalized sum separates part of the row-scale effect from this thresholding choice. FLAP supplies a distinct practical comparator using fluctuation scoring and bias compensation [2].

The contributions are to:

- Implement a mask-to-neuron Count rule with deterministic ties and physically narrower Qwen2.5 MLPs.
- Reimplement FLAP's WIFV score and mean-output bias compensation for the same two Qwen checkpoints, with uniform MLP budgets.
- Compare four selectors across six model-budget settings and analyze retained quality, discarded score mass, and removal-set overlap using recorded evidence.

Count loses to Wanda-sp on both primary metrics at all three 0.5B budgets. On 3B it has lower perplexity at all budgets, but its task-mean advantage reverses at 50%. These are observations about two checkpoints in one family, not a claim of a universally better selector. No unstructured or N:M sparse inference condition is evaluated.


```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

## 2. Related work

**From weights to channels.** Wanda assigns a weight an importance proportional to its magnitude and the norm of its input activation [1]. Its row-wise comparison groups motivate the Count rule, but the original unstructured mask is not itself a structured model. This study uses that mask only to rank MLP channels; it then deletes matching projection rows and columns. Wanda-sp, introduced as a structured comparator in FLAP's extended treatment, aggregates the same connection scores by column [2]. It is the main control because Count and Wanda-sp share the underlying statistic while changing its aggregation.

**Fluctuation and compensation.** FLAP scores structures by activation fluctuation, compensates for the removed mean contribution, and searches an adaptive allocation across layers and modules [2]. Here its WIFV score and bias compensation are reimplemented for Qwen2.5 MLPs, but allocation is deliberately fixed. This makes surviving MLP widths equal across methods. It does not reproduce FLAP's full adaptive pipeline or its published LLaMA tables. The official Qwen model cards identify the two base checkpoints used here [3], [4].

**Coupled structures and recovery.** LLM-Pruner groups dependent structures and uses low-rank recovery after pruning [5]. Here the coupled gate/up/down channel is fixed in advance, and no learned recovery is applied. This keeps the controlled comparison focused on selection.

**Evaluation.** C4 provides calibration inputs [6]; WikiText-2 provides a separate language-model test corpus [7]. The LM Evaluation Harness [8] evaluates seven complementary multiple-choice tasks [9]-[14]. Perplexity measures next-token likelihood, whereas task metrics measure decisions under specific prompts and answer normalization. A selector can rank differently under these two objectives. This study therefore reports both without treating one as an interchangeable proxy for the other.

## 3. Methodology

### 3.1. Calibration activations and connection scores

For one decoder MLP, let $Z\in\mathbb{R}^{N\times m}$ contain the activations entering `down_proj`, after the gated product, and let $W\in\mathbb{R}^{d\times m}$ be its weight matrix. Here $N$ is the number of calibration token positions, $m$ the intermediate width, and $d$ the hidden width. Column $j$ corresponds to one intermediate neuron. The implementation accumulates activation squared sums in FP32 and defines

$$a_j=\lVert Z_{:j}\rVert_2,\qquad s_{ij}=|W_{ij}|a_j. \tag{1}$$

Deleting one connection with every other weight fixed changes that output row's calibration signal by $W_{ij}Z_{:j}$. Its squared norm is $W_{ij}^2a_j^2=s_{ij}^2$. This is a local identity for one deletion. Removing multiple channels introduces cross terms, and downstream layers further transform the perturbation; the identity does not guarantee end-to-end perplexity preservation.

### 3.2. Three ways to aggregate Wanda scores

Wanda-sp removes the $k=\lfloor rm\rfloor$ channels with the smallest column sums,

$$A_j=\sum_{i=1}^{d}s_{ij}. \tag{2}$$

Large outgoing scores can protect a channel even when many of its other connections are weak. Count instead marks the $\lfloor qm\rfloor$ lowest scores in each output row. If $B_{ij}=1$ denotes a marked connection, its removal key is

$$C_j=\sum_{i=1}^{d}B_{ij}. \tag{3}$$

Count removes the $k$ largest keys. The marking fraction $q$ and physical removal fraction $r$ are conceptually separate; all formal Count conditions set $q=r$. Stable sorting favors lower original channel indices on equal scores or keys. Surviving channels remain in their original order.


```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

### 3.3. Row normalization and physical pruning

A binary vote ignores how far a connection lies above or below a row's cutoff. To retain continuous information while reducing row-scale differences, the row-normalized rule uses

$$R_j=\sum_{i:\,\sum_k s_{ik}>0}\frac{s_{ij}}{\sum_{k=1}^{m}s_{ik}}, \tag{4}$$

and removes the smallest $R_j$. A zero-total row contributes zero. This is a useful intermediate comparator, although changing normalization and thresholding does not by itself isolate a unique causal mechanism.

Each method removes the same selected neuron indices from `gate_proj` rows, `up_proj` rows, and `down_proj` columns. Thus the surviving MLP matrices are dense and narrower. Attention is unchanged. Count, Wanda-sp, and row normalization retain surviving weights and apply no compensation, recovery, LoRA, or fine-tuning. Each model-budget condition starts from its pinned dense checkpoint and uses dense-model calibration statistics.

### 3.4. Reimplementing FLAP on Qwen2.5

The FLAP adaptation follows the WIFV score and bias compensation of An et al. [2]. A pre-forward hook on each `down_proj` collects post-gating activations. Parallel Welford updates in FP32 accumulate the mean $\mu_j$ and token-level sample variance $v_j$ across the same saved calibration input IDs used by the Wanda-based methods:

$$\mu_j=\frac{1}{N}\sum_{t=1}^{N}Z_{tj},\qquad v_j=\frac{1}{N-1}\sum_{t=1}^{N}(Z_{tj}-\mu_j)^2. \tag{5}$$

The channel score and compensated bias are

$$F_j=v_j\lVert W_{:j}\rVert_2^2,\qquad b'=b+W_{:D}\mu_D, \tag{6}$$

where $D$ is the set of $k$ lowest-scoring channels. If the down projection has no bias, one is created. The same index set slices all three projections, and the compensation is cast to the model's FP16 dtype. This replaces the removed channels' mean contribution, while their token-dependent deviations remain uncompensated. WIFV is an additive single-channel proxy; it omits cross-channel covariance for joint deletion.

Notebook cell D.2a implements this procedure. Before the six formal evaluations, D.2b checks a tiny FP32 Qwen model at all three budgets: accumulated moments, ranking against explicit mean-compensated single-channel deletion costs, compensated output equivalence, reduced widths, and finite outputs. These checks validate local implementation behavior, not the quality of a full pruned checkpoint.

**Table 1. Scope of the FLAP reimplementation.** Original-study facts are from [2]; the right column describes this experiment.

| Aspect | Original FLAP study | This implementation |
|---|---|---|
| Main base models | LLaMA 7B, 13B, 30B, 65B | Qwen2.5-0.5B and 3B |
| Allocation | Adaptive across layers and modules | Uniform per-layer MLP width; attention dense |
| Scoring and correction | WIFV and bias compensation | Reimplemented WIFV and bias compensation |
| Calibration | 1,024 samples by default; the corpus for the default main runs is not explicitly identified. | 128 × 2,048-token C4 windows, one fixed draw. |
| Language-model evaluation | WikiText-2 validation | WikiText-2 raw test |

The FLAP comparison changes both the scoring rule and compensation. It cannot attribute any quality gap to either component in isolation.


```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

## 4. Experimental protocol

### 4.1. Models, budgets, and calibration

The two base checkpoints are `Qwen/Qwen2.5-0.5B` and `Qwen/Qwen2.5-3B` [3], [4]. They have 24 and 36 decoder layers, hidden widths 896 and 2,048, and dense MLP widths 4,864 and 11,008. Exact checkpoint revisions appear in Appendix C. Table 2 gives the actual integer widths. A 50% MLP-width reduction is not a 50% whole-model parameter reduction: embeddings and attention remain present.

**Table 2. Uniform MLP widths and derived total-parameter reductions.** Parameter reductions use recorded dense and pruned counts for uncompensated selectors; FLAP additionally creates 21,504 and 73,728 bias parameters on 0.5B and 3B, respectively.

| Model | Dense width | Width at 20% | Width at 30% | Width at 50% | Total-parameter reduction at 50% |
|---|---:|---:|---:|---:|---:|
| Qwen2.5-0.5B | 4,864 | 3,892 | 3,405 | 2,432 | 31.76% |
| Qwen2.5-3B | 11,008 | 8,807 | 7,706 | 5,504 | 39.45% |

Calibration uses one saved draw from the recorded English C4 training shard: 128 windows of 2,048 tokens, or 262,144 token positions, with seed 0. Count and the two continuous Wanda selectors reuse saved dense activation norms. FLAP reads the same saved token IDs and computes means and variances from dense activations. Calibration is neither label training nor evaluation on WikiText-2. The design contains two dense references plus two models times three budgets times four selectors, giving 26 conditions. Budgets and model sizes are design conditions, not independent statistical replications.

### 4.2. Evaluation and metrics

WikiText-2 raw test text [7] is tokenized with the corresponding pinned model tokenizer, without added special tokens, and divided into non-overlapping 2,048-token windows. The incomplete tail is dropped. All recorded non-FLAP evaluations contain 146 windows and 298,862 scored next-token positions; perplexity is the exponential of summed negative log-likelihood divided by this count. The FLAP driver uses the same evaluator, although its surviving printed output does not preserve the per-run token-count records. Lower perplexity is better.

The seven full zero-shot tasks are BoolQ, PIQA, HellaSwag, WinoGrande, ARC-Easy, ARC-Challenge, and OpenBookQA [9]-[14]. The recorded harness version is 0.4.13, with batch size 2 and zero few-shot examples. BoolQ and WinoGrande use `acc`; the other tasks use `acc_norm`. The aggregate is an equally weighted mean of these seven metrics, expressed as a percentage. Appendix A gives every task score and Appendix B identifies evaluation splits and sizes. There is no generative sampling temperature or top-p setting: these are likelihood-based multiple-choice evaluations.

### 4.3. Validation, compute, and uncertainty

Each formal run uses one Tesla T4 GPU (16 GB) on Kaggle, with FP16 weights and forwards and FP32 statistics. Recorded environment details cover the 20 non-FLAP conditions; the FLAP driver's settings match the intended precision and protocol, but its raw environment records are unavailable. Saved FP32 structural reports validate Count and Wanda-sp at 20% on 0.5B, including exact survivor preservation, width/parameter checks, and agreement between masked and physically pruned outputs within a 0.001 tolerance. Their scope is not extended to every condition.

One condition's recorded evaluation time ranges from 1,445.0 to 1,495.2 seconds on 0.5B and from 2,358.2 to 3,710.8 seconds on 3B. These are evaluation-stage elapsed times, not controlled inference-speed measurements. Each condition has one recorded evaluation and one calibration draw. Task standard errors describe finite benchmark samples; they do not estimate calibration-seed variability or establish a paired significance test between methods.


```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

## 5. Results

### 5.1. Quality at matched widths

Tables 3 and 4 report every evaluated condition, with the corresponding dense baseline stated in each caption. The tables compare pruned methods only within a model and budget. The two model scales have different dense quality, so their absolute perplexity values are not interchangeable.

**Table 3. Qwen2.5-0.5B results.** Each cell gives WikiText-2 test perplexity (lower is better) / seven-task mean accuracy in percent (higher is better). The dense reference is **13.070 / 52.48**. Three budgets times four methods plus the dense reference give 13 conditions.

| MLP removal | Count | Wanda-sp | Row-norm | MLP-only FLAP |
|---|---|---|---|---|
| 20% | 20.373 / 48.21 | 19.748 / 48.43 | 19.786 / 48.51 | 20.761 / 47.96 |
| 30% | 27.158 / 45.18 | 26.078 / 45.86 | 25.737 / 45.72 | 26.775 / 45.34 |
| 50% | 67.561 / 40.63 | 56.401 / 40.81 | 54.756 / 40.96 | 66.252 / 41.02 |

**Table 4. Qwen2.5-3B results.** Format and metric directions match Table 3. The dense reference is **8.030 / 65.84**; again there are 13 conditions including the dense reference. FLAP values retain the notebook's printed precision.

| MLP removal | Count | Wanda-sp | Row-norm | MLP-only FLAP |
|---|---|---|---|---|
| 20% | 12.717 / 59.87 | 12.954 / 59.49 | 12.993 / 59.06 | 12.187 / 60.39 |
| 30% | 16.524 / 54.91 | 16.961 / 54.81 | 16.988 / 54.75 | 15.199 / 55.98 |
| 50% | 29.326 / 46.46 | 30.542 / 46.55 | 30.902 / 46.86 | 27.627 / 46.98 |

On 0.5B, Wanda-sp has lower perplexity and higher mean accuracy than Count at every budget. At 20%, Count's perplexity is 20.373 versus 19.748, while the means are 48.21% and 48.43%. At 50%, the perplexity gap widens to 11.160, or 19.79% relative to Wanda-sp; the task-mean gap is only -0.17 percentage points. Perplexity and downstream accuracy therefore reflect different magnitudes of degradation.

On 3B, Count has lower perplexity than Wanda-sp at all three budgets. Its relative differences are -1.83%, -2.58%, and -3.98% at 20%, 30%, and 50%. Task means favor Count by 0.38 and 0.09 percentage points at 20% and 30%, but favor Wanda-sp by 0.09 points at 50%. This last condition is a concrete counterexample to treating better language-model perplexity as a guarantee of better average task performance.

Every pruned condition is worse than its dense reference on both aggregate metrics. For example, at 50% removal Count's mean falls by 11.84 points on 0.5B and by 19.37 points on 3B. The best pruned 3B condition at that budget, MLP-only FLAP, still falls from 65.84% to 46.98%. Compression therefore carries a large quality cost in these models without fine-tuning.

### 5.2. Row-normalized Wanda and FLAP

On 0.5B, row normalization obtains the lowest perplexity at 30% and 50%, reaching 54.756 at 50%, compared with 56.401 for Wanda-sp and 67.561 for Count. The best task mean at 50% is instead FLAP's 41.02%, only 0.06 points above row normalization at displayed precision. These small accuracy gaps are descriptive rankings, not evidence of statistical superiority.

On 3B, the FLAP adaptation has the lowest perplexity at every budget. Its observed task means also rank first, but every lead is below two approximate unpaired standard errors (Section 5.4). At 30%, it reaches 15.199 perplexity and 55.98% mean accuracy, compared with Count's 16.524 and 54.91%. Both selection and compensation may contribute; this experiment does not separate them.


```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

### 5.3. The Count-versus-sum effect changes with checkpoint

Figure 1 compares Count with Wanda-sp, using Wanda-sp as the relative-perplexity denominator. Connecting observed budgets is a visual guide, not a measurement at intermediate rates.

![Figure 1. Count minus Wanda-sp at matched widths. Negative PPL differences and positive task-mean differences favor Count. Bottom bars show ±1 approximate unpaired SE derived from per-task harness errors: benchmark-sample noise only, excluding calibration variation. PPL has no bars because per-window losses were not saved.](figures/count_vs_wanda_sp.png){width=6.15in}

Count's relative perplexity disadvantage grows with removal on 0.5B, while its advantage grows on 3B. Task-mean differences remain below 0.7 percentage points: the largest magnitude is -0.68 points at 0.5B/30%, compared with +0.09 at 3B/30%. The ranking is checkpoint-dependent, with no consistent benefit from binary voting.

Row normalization improves 0.5B perplexity over Wanda-sp at the two larger budgets, while Count remains worse than both continuous alternatives. On 3B, Count has lower perplexity than both at every budget. With these variants and one draw, neither row scaling nor binarization can be assigned sole responsibility.

### 5.4. Individual tasks and uncertainty

Appendix A retains every task score. On 0.5B, BoolQ remains near the recorded majority-label baseline under most conditions, while HellaSwag and ARC-Easy degrade markedly. At 50%, Count scores 31.72% and 34.43% on the latter tasks versus dense scores of 52.13% and 58.75%. At 3B/20%, Count exceeds Wanda-sp on BoolQ but scores lower on HellaSwag and WinoGrande. The equal-weight mean balances these tradeoffs.

Across the 26 recorded conditions, the seven-task mean has a supplied standard error of 0.46-0.49 percentage points. Using $SE_{A-B}=\sqrt{SE_A^2+SE_B^2}$ gives an approximate unpaired difference SE of 0.65-0.69 points for the 36 within-model, within-budget pruned-method comparisons. None reaches 2 SE. The largest gap is FLAP minus row normalization at 3B/20%: 1.33 points ($z=1.95$). The largest Count/Wanda-sp gap is 1.02 SE (rounded).

These errors describe benchmark-sample noise, not calibration-draw variability; FLAP errors use rounded accuracies. Shared examples make comparisons paired. The unpaired approximation is conservative when paired errors have nonnegative covariance, but covariance and per-example predictions are unavailable. It is a descriptive scale, not a paired significance test or evidence of equivalence.


```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

### 5.5. What the discarded connections reveal

The diagnostic score matrix is the same $S$ used for selection. Lost score mass is $\sum_{j\in D,i}s_{ij}/\sum_{j,i}s_{ij}$. For a fraction $f$, define the top set as the $\max(1,\lfloor fdm\rfloor)$ highest-scoring entries in a layer. The top-score loss is the fraction of that original top set whose columns were removed. It is not the fraction of deleted connections that were important. Table 5 and Figure 2 average each layer's fraction equally across 24 or 36 layers.

**Table 5. Diagnostic means across layers.** Score-mass and top-0.1% losses are percentages, shown as Count / Wanda-sp. Jaccard is the mean intersection-over-union of their removed-channel sets on the same calibration draw.

| Model | MLP removal | Lost score mass (%) | Lost top 0.1% (%) | Mean Jaccard |
|---|---:|---:|---:|---:|
| 0.5B | 20% | 14.185 / 13.999 | 2.781 / 1.561 | 0.7152 |
| 0.5B | 30% | 22.161 / 22.007 | 3.378 / 2.028 | 0.8083 |
| 0.5B | 50% | 39.469 / 39.369 | 4.656 / 3.123 | 0.9100 |
| 3B | 20% | 11.096 / 11.017 | 2.186 / 0.550 | 0.8363 |
| 3B | 30% | 17.753 / 17.688 | 2.566 / 0.814 | 0.8937 |
| 3B | 50% | 32.865 / 32.822 | 3.376 / 1.464 | 0.9520 |

![Figure 2. Fraction of original top-0.1% Wanda connections lost, averaged equally over layers. Count discards more of this high-score subset at every model-budget setting, even where its perplexity is better. Different markers and line styles distinguish the methods.](figures/lost_high_scores.png){width=6.7in}

At the originally inspected 0.5B/30% condition, Count loses 3.378% of the original top-0.1% connections versus 2.028% for Wanda-sp. The corresponding top-1% losses are 2.694% and 1.866%. A channel can therefore accumulate many removal votes while retaining a few strong outgoing connections. This is consistent with a limitation of binary aggregation, but it is not a causal test of those connections.

The extended diagnostics cover 18 saved plans and 540 layer-selector rows; these are not extra model evaluations. Across 180 paired layers, Count's top-0.1% loss exceeds Wanda-sp's in 160 and ties it in 20. However, Count also has better 3B perplexity at all budgets. High-score loss alone consequently cannot explain which selector wins. Wanda-sp minimizes its own removed column-sum mass by construction, making its lower score-mass loss partly an objective-level identity, not independent evidence of better downstream quality. The overlap values describe differences between selectors on one draw, not resampling stability.


```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

## 6. Discussion

### 6.1. What the comparison establishes

Count defines a valid structured rule at the same widths and surviving-weight treatment as the continuous sum. It does not consistently preserve quality: Count loses all 0.5B comparisons on both metrics, improves 3B perplexity at all budgets, and loses its small 3B task-mean advantage at 50%. The mixed result limits any general recommendation.

The diagnostics expose a possible failure mode: many weak outgoing connections can outvote a few high-scoring ones. Yet this also occurs on 3B, where Count has lower perplexity. High-score loss is therefore an incomplete explanation. Channel correlations, layer sensitivity, and the mismatch between local scores and end-to-end likelihood remain plausible, untested mechanisms.

The FLAP reimplementation adds a complementary result. At equal surviving MLP widths, it gives the lowest 3B perplexity at every budget. Its observed task-mean leads are all below two approximate unpaired standard errors and do not establish a reliable accuracy advantage. At 0.5B the result is mixed, and row normalization has substantially better perplexity at the largest budget. Differences from the published FLAP setting include model family and scale, fixed MLP-only allocation, and the WikiText split. Direct numerical comparisons to the authors' LLaMA tables would confound these factors.

### 6.2. Limitations and reproducibility boundaries

Coverage is limited to two base checkpoints in one family, three budgets, one C4 draw and seed, one language-model test corpus, and seven tasks. The two checkpoints differ in architecture dimensions as well as scale, so the reversal cannot be attributed to parameter count alone. No repeat-draw confidence interval, independent threshold study, or progressive-calibration result is available. The notebook's proposed E.1-E.3 extensions were not executed for this paper.

Twenty conditions have full-precision journals and raw task outputs. The six FLAP evaluations survive as notebook completion lines and printed metrics: perplexity to three decimals and accuracy fractions to four. Their printed task means are preserved rather than recomputed from already rounded components. No extra precision, raw FLAP journal, or missing environment record is reconstructed. Original non-FLAP plans, activation norms, and calibration token IDs are available in the accompanying checkpoint archive, enabling inspection of selection and diagnostics. Pruned model checkpoints and per-example task predictions are not released in this package.

Benchmark standard errors quantify finite-sample uncertainty under their assumptions. They do not capture calibration variation, paired response covariance, implementation differences, or prompt sensitivity. No deployment benchmark is available: tensor counts establish parameter reduction, but evaluation durations do not establish speedup, memory reduction, or cold-start pruning cost.

### 6.3. Focused next experiments

The most direct next step is to repeat the Count/Wanda-sp comparison over independently sampled C4 draws, preserving paired data and reporting variation in both quality and selected channels. Then vary $q$ while holding $r$ fixed to test whether the formal choice $q=r$ contributes to failure at high pruning. A matched FLAP ablation with compensation off, and a corresponding compensation-on Wanda comparator, would separate score choice from mean correction. Layer-adaptive budgets can follow once these local comparisons are understood.

## 7. Conclusion

This study translated Wanda's connection-level pruning decisions into whole-neuron votes and evaluated the resulting Count rule alongside two continuous alternatives and a Qwen2.5 reimplementation of FLAP scoring and compensation. At 50% MLP-width removal, Count's perplexity is 19.79% higher than Wanda-sp on 0.5B but 3.98% lower on 3B; its mean task accuracy is slightly lower on both. MLP-only FLAP has the lowest pruned 3B perplexity at all budgets; its observed task-mean leads remain below two approximate unpaired standard errors. The findings support a bounded conclusion: counting is checkpoint-dependent, and local high-score preservation alone does not predict the final ranking. Repeated paired calibration draws are needed before generalizing that conclusion.


```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# References

[1] M. Sun, Z. Liu, A. Bair, and J. Z. Kolter, “A simple and effective pruning approach for large language models,” in *International Conference on Learning Representations (ICLR)*, 2024. https://arxiv.org/abs/2306.11695.

[2] Y. An, X. Zhao, T. Yu, M. Tang, and J. Wang, “Fluctuation-based adaptive structured pruning for large language models,” *Proceedings of the AAAI Conference on Artificial Intelligence*, vol. 38, no. 10, pp. 10865-10873, 2024, doi: 10.1609/aaai.v38i10.28960. Extended manuscript: https://arxiv.org/abs/2312.11983. Full text: https://arxiv.org/html/2312.11983v1.

[3] Qwen Team, “Qwen2.5-0.5B,” Hugging Face model card, 2024. https://huggingface.co/Qwen/Qwen2.5-0.5B (accessed Dec. 4, 2026).

[4] Qwen Team, “Qwen2.5-3B,” Hugging Face model card, 2024. https://huggingface.co/Qwen/Qwen2.5-3B (accessed Dec. 4, 2026).

[5] X. Ma, G. Fang, and X. Wang, “LLM-Pruner: On the structural pruning of large language models,” in *Advances in Neural Information Processing Systems*, vol. 36, 2023. https://proceedings.neurips.cc/paper_files/paper/2023/hash/44956951349095f74492a5471128a7e0-Abstract-Conference.html. doi: 10.52202/075280-0950.

[6] C. Raffel et al., “Exploring the limits of transfer learning with a unified text-to-text transformer,” *Journal of Machine Learning Research*, vol. 21, no. 140, pp. 1-67, 2020. https://jmlr.org/papers/v21/20-074.html.

[7] S. Merity, C. Xiong, J. Bradbury, and R. Socher, “Pointer sentinel mixture models,” in *International Conference on Learning Representations (ICLR)*, 2017. https://arxiv.org/abs/1609.07843. Conference PDF: https://openreview.net/pdf?id=Byj72udxe.

[8] L. Sutawika et al., “EleutherAI/lm-evaluation-harness: v0.4.13,” Zenodo, Aug. 31, 2026, doi: 10.5281/zenodo.22214970. https://zenodo.org/records/22214970. Release: https://github.com/EleutherAI/lm-evaluation-harness/tree/v0.4.13.

[9] C. Clark, K. Lee, M.-W. Chang, T. Kwiatkowski, M. Collins, and K. Toutanova, “BoolQ: Exploring the surprising difficulty of natural yes/no questions,” in *Proceedings of NAACL-HLT*, 2019, pp. 2924-2936, doi: 10.18653/v1/N19-1300. https://aclanthology.org/N19-1300/.

[10] Y. Bisk, R. Zellers, R. Le Bras, J. Gao, and Y. Choi, “PIQA: Reasoning about physical commonsense in natural language,” in *Proceedings of the AAAI Conference on Artificial Intelligence*, vol. 34, no. 5, 2020, pp. 7432-7439, doi: 10.1609/aaai.v34i05.6239. Available: https://arxiv.org/abs/1911.11641.

[11] R. Zellers, A. Holtzman, Y. Bisk, A. Farhadi, and Y. Choi, “HellaSwag: Can a machine really finish your sentence?” in *Proceedings of ACL*, 2019, pp. 4791-4800, doi: 10.18653/v1/P19-1472. https://aclanthology.org/P19-1472/.

[12] K. Sakaguchi, R. Le Bras, C. Bhagavatula, and Y. Choi, “WinoGrande: An adversarial Winograd schema challenge at scale,” in *Proceedings of the AAAI Conference on Artificial Intelligence*, vol. 34, no. 5, 2020, pp. 8732-8740, doi: 10.1609/aaai.v34i05.6399. Available: https://arxiv.org/abs/1907.10641.

[13] P. Clark et al., “Think you have solved question answering? Try ARC, the AI2 reasoning challenge,” arXiv:1803.05457, 2018, doi: 10.48550/arXiv.1803.05457. https://arxiv.org/abs/1803.05457.

[14] T. Mihaylov, P. Clark, T. Khot, and A. Sabharwal, “Can a suit of armor conduct electricity? A new dataset for open book question answering,” in *Proceedings of EMNLP*, 2018, pp. 2381-2391, doi: 10.18653/v1/D18-1260. https://aclanthology.org/D18-1260/.


```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# Appendix A. Complete per-task results

**Table A1. Qwen2.5-0.5B, all 13 conditions.** All entries except removal $r$ are percentages. BQ = BoolQ; HS = HellaSwag; WG = WinoGrande; AE/AC = ARC-Easy/Challenge. BoolQ and WinoGrande use accuracy; the other tasks use normalized accuracy. Mean weights the seven tasks equally. Values are rounded only for display; FLAP's printed mean is preserved.

| Method | r | BQ | PIQA | HS | WG | AE | AC | OBQA | Mean |
|---|---|---|---|---|---|---|---|---|---|
| Dense | 0% | 62.42 | 69.97 | 52.13 | 56.35 | 58.75 | 32.51 | 35.20 | 52.48 |
| Count | 20% | 62.17 | 66.87 | 43.77 | 54.85 | 51.01 | 27.82 | 31.00 | 48.21 |
| Wanda-sp | 20% | 62.17 | 67.25 | 43.90 | 54.46 | 51.60 | 28.41 | 31.20 | 48.43 |
| Row-norm | 20% | 62.17 | 66.32 | 43.78 | 54.78 | 51.35 | 28.75 | 32.40 | 48.51 |
| MLP-only FLAP | 20% | 62.17 | 66.49 | 43.28 | 55.72 | 49.24 | 27.99 | 30.80 | 47.96 |
| Count | 30% | 62.17 | 63.76 | 39.31 | 54.06 | 43.86 | 25.09 | 28.00 | 45.18 |
| Wanda-sp | 30% | 62.17 | 63.66 | 39.12 | 54.85 | 45.24 | 25.60 | 30.40 | 45.86 |
| Row-norm | 30% | 62.17 | 64.31 | 39.17 | 54.70 | 45.24 | 25.26 | 29.20 | 45.72 |
| MLP-only FLAP | 30% | 62.14 | 64.09 | 39.01 | 54.46 | 44.65 | 25.26 | 27.80 | 45.34 |
| Count | 50% | 62.20 | 57.45 | 31.72 | 50.83 | 34.43 | 23.21 | 24.60 | 40.63 |
| Wanda-sp | 50% | 62.17 | 58.60 | 32.03 | 50.51 | 35.31 | 23.04 | 24.00 | 40.81 |
| Row-norm | 50% | 62.20 | 58.65 | 32.07 | 51.38 | 34.89 | 22.53 | 25.00 | 40.96 |
| MLP-only FLAP | 50% | 61.93 | 59.03 | 31.99 | 51.46 | 36.70 | 22.44 | 23.60 | 41.02 |

**Table A2. Qwen2.5-3B, all 13 conditions.** Abbreviations, metrics, and rounding match Table A1. The two tables contain 26 distinct model-selector-budget conditions exactly once.

| Method | r | BQ | PIQA | HS | WG | AE | AC | OBQA | Mean |
|---|---|---|---|---|---|---|---|---|---|
| Dense | 0% | 77.25 | 78.84 | 73.51 | 68.59 | 73.23 | 47.44 | 42.00 | 65.84 |
| Count | 20% | 74.01 | 75.90 | 64.34 | 64.88 | 61.32 | 38.23 | 40.40 | 59.87 |
| Wanda-sp | 20% | 72.08 | 75.03 | 64.83 | 65.04 | 60.86 | 37.97 | 40.60 | 59.49 |
| Row-norm | 20% | 72.08 | 74.92 | 64.54 | 64.80 | 60.06 | 37.20 | 39.80 | 59.06 |
| MLP-only FLAP | 20% | 75.35 | 75.30 | 64.48 | 67.17 | 62.79 | 38.23 | 39.40 | 60.39 |
| Count | 30% | 64.80 | 71.22 | 57.86 | 62.19 | 56.78 | 32.51 | 39.00 | 54.91 |
| Wanda-sp | 30% | 65.29 | 71.82 | 58.02 | 61.56 | 55.93 | 32.68 | 38.40 | 54.81 |
| Row-norm | 30% | 65.35 | 71.76 | 58.00 | 61.40 | 55.81 | 32.51 | 38.40 | 54.75 |
| MLP-only FLAP | 30% | 69.66 | 72.63 | 57.62 | 63.30 | 57.62 | 33.45 | 37.60 | 55.98 |
| Count | 50% | 62.17 | 66.21 | 44.35 | 55.64 | 40.07 | 26.19 | 30.60 | 46.46 |
| Wanda-sp | 50% | 62.26 | 65.67 | 43.98 | 55.56 | 40.82 | 26.96 | 30.60 | 46.55 |
| Row-norm | 50% | 62.17 | 66.16 | 44.36 | 55.96 | 40.57 | 26.62 | 32.20 | 46.86 |
| MLP-only FLAP | 50% | 62.17 | 66.87 | 44.22 | 56.43 | 42.63 | 26.96 | 29.60 | 46.98 |

The machine-readable `results/COE749_results_26_runs.csv` retains source precision and a `metric_source` field for every row. Values measured for non-FLAP methods come from the original 20-row journal. The six FLAP rows come from notebook cell D.2d and are not additional entries in that journal. Averages of rounded appendix values can differ slightly from the printed mean.


```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# Appendix B. Evaluation definitions and uncertainty

**Table B1. Primary task metrics and evaluation sizes.** These are the actual recorded harness task configurations for the 20 non-FLAP runs; FLAP invokes the same task list. Full outputs include the rendered prompt templates and answer-choice mappings.

| Task | Split | Examples | Primary metric | Reference |
|---|---|---:|---|---|
| BoolQ | validation | 3,270 | acc | [9] |
| PIQA | validation | 1,838 | acc_norm | [10] |
| HellaSwag | validation | 10,042 | acc_norm | [11] |
| WinoGrande | validation | 1,267 | acc | [12] |
| ARC-Easy | test | 2,376 | acc_norm | [13] |
| ARC-Challenge | test | 1,172 | acc_norm | [13] |
| OpenBookQA | test | 500 | acc_norm | [14] |

The harness predicts the highest-scoring answer choice using log likelihood. `acc_norm` applies the task implementation's answer-length normalization before selecting the answer. The project uses zero-shot prompts from the recorded harness configuration rather than custom prompt tuning. WinoGrande's task configuration defines its partial-context likelihood protocol. Appendix tables report the primary metric consistently instead of mixing accuracy and normalized accuracy across methods.

For a task accuracy $p$ on $n$ examples, the supplied standard error is $\sqrt{p(1-p)/(n-1)}$. For FLAP, it is an approximation from printed $p$ and the task size. The supplied aggregate error combines the seven task standard errors as $\sqrt{\sum_t SE_t^2}/7$, assuming no covariance across task estimates. This describes benchmark-sample uncertainty only. Differences between methods on the same examples are paired; their uncertainty requires response-level covariance or a paired resampling analysis. The package has no such inference, so the paper does not label small method gaps statistically significant.

The supplied `task_standard_errors.csv` is preserved for provenance. Its two ARC-Challenge flags at 0.5B/50% for row normalization and FLAP incorrectly label results more than two standard errors below 25% as "within" that distance. A corrected derived table is supplied separately. The accuracy and standard-error values are unaffected, and the paper does not use those flags to rank methods.

**Parameter accounting.** With $L$ layers, hidden width $d$, intermediate width $m$, and $k=\lfloor rm\rfloor$ removed channels, slicing the three bias-free MLP matrices removes $3Ldk$ weights. The original 0.5B total is 494,032,768 parameters and the original 3B total is 3,085,938,688. At 50%, the uncompensated totals are 337,139,584 and 1,868,541,952. The FLAP implementation analytically adds $Ld$ down-projection bias values; these are calculated counts, not recovered FLAP model records.


```{=openxml}
<w:p><w:r><w:br w:type="page"/></w:r></w:p>
```

# Appendix C. Reproduction and artifact map

**Table C1. Pinned sources and settings.** Revision strings are recorded artifact identifiers, not claims that the current default branch is unchanged.

| Source | Recorded identifier |
|---|---|
| Qwen2.5-0.5B | 060db6499f32faf8b98477b0a26969ef7d8b9987 |
| Qwen2.5-3B | 3aab1f1954e9cc14eb9509a215f9e5ca08227a9b |
| C4 | aa4cb21bdc20c67bec1d96093b307ff3ccc3db08 |
| WikiText-2 | b08601e04326c79dfdd32d625aee71d232d685c3 |

C4 uses `allenai/c4`, English shard `en/c4-train.00000-of-01024.json.gz`. WikiText uses `Salesforce/wikitext`, configuration `wikitext-2-raw-v1`, test split. The saved C4 sampling records identify row positions, URLs, and window offsets; the checkpoint archive contains the original token tensors and dense activation norms. Calibration is fixed at 128 sequences of length 2,048, seed 0, draw 0, dense mode. Formal WikiText evaluation length is 2,048; task batch size is 2; model dtype is FP16.

Recorded non-FLAP software is Python 3.13.16, PyTorch 2.11.0+cu130, Transformers 5.20.2, Datasets 4.8.5, Accelerate 1.15.0, and lm-eval 0.4.13. These historical records are separate from a later CPU verification environment. The six FLAP conditions do not retain independent environment JSONs. Exact run settings are in each run's `config.json`; model records contain architecture and parameter counts.

**Table C2. Map from paper claims to repository evidence.** Paper snapshot: tag `v1.0`, <https://github.com/ziadch4/coe749-wanda-guided-neuron-selection/tree/v1.0>.

| Evidence or operation | Repository path |
|---|---|
| Main results and per-task appendix | `results/COE749_results_26_runs.csv` |
| Non-FLAP journal, configs, PPL and harness outputs | `results/raw/results.jsonl`; `results/raw/runs/` |
| Six printed FLAP runs | `notebooks/flap-runs.ipynb`, D.2d |
| FLAP scoring, compensation and tiny validation | `notebooks/flap-runs.ipynb`, D.2a-D.2b |
| Count and continuous score definitions | `wgns/selectors.py` |
| Physical surgery and stored plan diagnostics | `wgns/pruning.py`; `wgns/diagnostics.py` |
| Perplexity and task evaluators | `wgns/eval_ppl.py`; `wgns/eval_tasks.py` |
| Loss diagnostics and selector overlap | `results/lost_scores_all_plans.csv`; `results/selector_overlap.csv` |
| Original saved plans and calibration tensors | `artifacts/wgns_d1_20runs.zip` |
| Paper source and data-derived figures | `paper/build_paper.py`; `paper/manuscript.md`; `paper/figures/` |

To inspect the historical selections, extract the checkpoint archive and read its `wgns_out/runs/*/plan.pt` files in a compatible PyTorch environment. The archived plans store selected indices and layer statistics; their presence does not substitute for a fresh GPU replication. To repeat model evaluation, follow `docs/REPRODUCIBILITY.md`, restore the pinned revisions and saved calibration inputs, then run the main and FLAP notebook sections. The source notebooks preserve the executed implementation. The proposed resampling, independent-threshold, and progressive-calibration sections should be treated as future experiments.
