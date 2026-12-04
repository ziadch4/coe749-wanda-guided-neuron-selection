#!/usr/bin/env python3
"""Build paper tables/figures from supplied result CSVs, then DOCX via Pandoc.
Requires pandas, matplotlib, python-docx, and pandoc. PDF is rendered from DOCX.
No model evaluation is performed and no experimental measurement is synthesized.
"""
from pathlib import Path
import json, math, re, subprocess, copy, itertools
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
ROOT=Path(__file__).resolve().parents[1]; OUT=Path(__file__).resolve().parent
D=pd.read_csv(ROOT/'results/COE749_results_26_runs.csv')
L=pd.read_csv(ROOT/'results/lost_scores_all_plans.csv')
O=pd.read_csv(ROOT/'results/selector_overlap.csv')
SE=pd.read_csv(ROOT/'results/task_standard_errors.csv')
SE=SE[SE.task=='seven_task_mean'].copy()
methods=['count','wanda_sp','rownorm','flap_wifv']; names={'dense':'Dense','count':'Count','wanda_sp':'Wanda-sp','rownorm':'Row-norm','flap_wifv':'MLP-only FLAP'}
models=['Qwen/Qwen2.5-0.5B','Qwen/Qwen2.5-3B']
def row(model,sel,r): return D[(D.model==model)&(D.selector==sel)&(D.r==r)].iloc[0]
def mean_se(model,sel,rate):
 return float(SE[(SE.model==model)&(SE.selector==sel)&(SE.r==rate)].iloc[0].stderr)
def comparison(model,a,b,rate):
 x,y=row(model,a,rate),row(model,b,rate)
 gap=100*float(x.task_mean-y.task_mean)
 se=100*math.hypot(mean_se(model,a,rate),mean_se(model,b,rate))
 return {'model':model,'r':rate,'method_a':a,'method_b':b,'difference_pp':gap,'unpaired_difference_se_pp':se,'absolute_gap_over_se':abs(gap)/se}
comparisons=[comparison(model,a,b,rate) for model in models for rate in [.2,.3,.5] for a,b in itertools.combinations(methods,2)]
count_wanda_uncertainty=[comparison(model,'count','wanda_sp',rate) for model in models for rate in [.2,.3,.5]]
assert len(SE)==26 and len(comparisons)==36
assert max(c['absolute_gap_over_se'] for c in comparisons)<2
mean_se_range=[100*float(SE.stderr.min()),100*float(SE.stderr.max())]
diff_se_range=[min(c['unpaired_difference_se_pp'] for c in comparisons),max(c['unpaired_difference_se_pp'] for c in comparisons)]
largest_comparison=max(comparisons,key=lambda c:abs(c['difference_pp']))
if largest_comparison['difference_pp']<0:
 largest_comparison=comparison(largest_comparison['model'],largest_comparison['method_b'],largest_comparison['method_a'],largest_comparison['r'])
def table(headers, rows):
 return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def main_table(model):
 rows=[]
 for rate in [.2,.3,.5]:
  vals=[f'{rate:.0%}']
  for m in methods:
   v=row(model,m,rate); vals.append(f'{v.ppl:.3f} / {v.task_mean*100:.2f}')
  rows.append(vals)
 return table(['MLP removal','Count','Wanda-sp','Row-norm','MLP-only FLAP'],rows)
def tasks_table(model):
 rows=[]
 for rate in [0,.2,.3,.5]:
  for m in ['dense'] if rate==0 else methods:
   v=row(model,m,rate); rows.append([names[m],f'{rate:.0%}']+[f'{v[k]*100:.2f}' for k in ['boolq','piqa','hellaswag','winogrande','arc_easy','arc_challenge','openbookqa','task_mean']])
 return table(['Method','r','BQ','PIQA','HS','WG','AE','AC','OBQA','Mean'],rows)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.titlesize':11,'axes.labelsize':9,'savefig.dpi':220})
fig,axs=plt.subplots(2,2,figsize=(7,4.2),sharex=True)
for col,model in enumerate(models):
 rates=[.2,.3,.5]; cs=[row(model,'count',r) for r in rates]; ws=[row(model,'wanda_sp',r) for r in rates]
 a=[100*(c.ppl/w.ppl-1) for c,w in zip(cs,ws)]; b=[100*(c.task_mean-w.task_mean) for c,w in zip(cs,ws)]
 for ax,vals,color in [(axs[0,col],a,'#1c527b'),(axs[1,col],b,'#a04b2f')]:
  ax.axhline(0,color='#727272',linewidth=.8)
  if ax is axs[1,col]:
   errors=[comparison(model,'count','wanda_sp',r)['unpaired_difference_se_pp'] for r in rates]
   ax.errorbar([20,30,50],vals,yerr=errors,fmt='o-',color=color,lw=1.7,capsize=3,elinewidth=1)
  else: ax.plot([20,30,50],vals,'o-',color=color,lw=1.7)
  ax.grid(axis='y',color='#dddddd',linewidth=.5); ax.set_xticks([20,30,50]); ax.margins(y=.35)
  for x,y in zip([20,30,50],vals):
   offset=((-8,4) if x==50 else (8,4)) if ax is axs[1,col] else ((8,-13) if x==20 and y<0 else (0,7 if y>=0 else -13))
   align=('right' if x==50 else 'left') if ax is axs[1,col] else ('left' if x==20 and y<0 else 'center')
   ax.annotate(f'{y:+.2f}',(x,y),xytext=offset,textcoords='offset points',ha=align,fontsize=8)
 axs[0,col].set_title(model.split('/')[-1]);axs[1,col].set_xlabel('MLP-width removal (%)')
axs[0,0].set_ylabel('Relative PPL difference (%)\nCount minus Wanda-sp');axs[1,0].set_ylabel('Task-mean difference (pp)\nCount minus Wanda-sp')
fig.tight_layout(); fig.savefig(OUT/'figures/count_vs_wanda_sp.png',bbox_inches='tight');fig.savefig(OUT/'figures/count_vs_wanda_sp.pdf',bbox_inches='tight');plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(7,2.7),sharey=True)
for ax,model in zip(axs,models):
 for sel,color,marker,ls in [('count','#1c527b','o','-'),('wanda_sp','#a04b2f','s','--'),('rownorm','#58734b','^',':')]:
  g=L[(L.model==model)&(L.selector==sel)].groupby('r')['lost_top0.001'].mean()
  ax.plot(g.index*100,g.values*100,label=names[sel],color=color,marker=marker,linestyle=ls,lw=1.5)
 ax.set_title(model.split('/')[-1]);ax.set_xlabel('MLP-width removal (%)');ax.set_xticks([20,30,50]);ax.grid(axis='y',color='#dddddd',lw=.5)
axs[0].set_ylabel('Top-0.1% connections lost (%)\nMean over layers',labelpad=7)
axs[1].legend(frameon=False,fontsize=8,loc='upper left');fig.tight_layout();fig.savefig(OUT/'figures/lost_high_scores.png',bbox_inches='tight');fig.savefig(OUT/'figures/lost_high_scores.pdf',bbox_inches='tight');plt.close(fig)
# Native DOCX reference styles; the final document is generated from Markdown.
ref=Document(); sec=ref.sections[0];sec.page_width=Inches(8.5);sec.page_height=Inches(11)
sec.top_margin=sec.bottom_margin=Inches(.75);sec.left_margin=sec.right_margin=Inches(.8)
sec.header_distance=sec.footer_distance=Inches(.35)
for s in ref.styles:
 if s.type in (1,2):
  s.font.name='Times New Roman';s.font.color.rgb=RGBColor(0,0,0)
for nm in ['Normal','Body Text','First Paragraph']:
 s=ref.styles[nm] if nm in ref.styles else ref.styles.add_style(nm,1);s.font.size=Pt(11);s.paragraph_format.space_after=Pt(4);s.paragraph_format.line_spacing=1.0
for nm,sz in [('Title',17),('Subtitle',11),('Heading 1',13),('Heading 2',11),('Heading 3',11)]:
 s=ref.styles[nm];s.font.size=Pt(sz);s.paragraph_format.space_before=Pt(10);s.paragraph_format.space_after=Pt(5)
 if nm.startswith('Heading'):s.font.bold=True;s.paragraph_format.keep_with_next=True
for nm in ['Caption','Table Caption','Image Caption']:
 if nm in ref.styles:ref.styles[nm].font.size=Pt(9.5)
for border in ref.styles['Title'].element.xpath('./w:pPr/w:pBdr/w:bottom'):border.set(qn('w:val'),'nil')
p=sec.footer.paragraphs[0];p.alignment=WD_ALIGN_PARAGRAPH.CENTER
r=p.add_run();r.font.size=Pt(9);f=OxmlElement('w:fldSimple');f.set(qn('w:instr'),'PAGE');r._r.addnext(f)
ref.core_properties.comments=''
ref.save(OUT/'reference.docx')
PB='\n\n```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```\n\n'
pages=[]
pages.append(r'''# From Unstructured to Structured Pruning: Evaluating Wanda-Guided Neuron Selection in Language Models {.unnumbered}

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
''')
pages.append(r'''## 2. Related work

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
''')
pages.append(r'''### 3.3. Row normalization and physical pruning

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
''')
pages.append(r'''## 4. Experimental protocol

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
''')
pages.append(r'''## 5. Results

### 5.1. Quality at matched widths

Tables 3 and 4 report every evaluated condition, with the corresponding dense baseline stated in each caption. The tables compare pruned methods only within a model and budget. The two model scales have different dense quality, so their absolute perplexity values are not interchangeable.

**Table 3. Qwen2.5-0.5B results.** Each cell gives WikiText-2 test perplexity (lower is better) / seven-task mean accuracy in percent (higher is better). The dense reference is **13.070 / 52.48**. Three budgets times four methods plus the dense reference give 13 conditions.

'''+main_table(models[0])+r'''

**Table 4. Qwen2.5-3B results.** Format and metric directions match Table 3. The dense reference is **8.030 / 65.84**; again there are 13 conditions including the dense reference. FLAP values retain the notebook's printed precision.

'''+main_table(models[1])+r'''

On 0.5B, Wanda-sp has lower perplexity and higher mean accuracy than Count at every budget. At 20%, Count's perplexity is 20.373 versus 19.748, while the means are 48.21% and 48.43%. At 50%, the perplexity gap widens to 11.160, or 19.79% relative to Wanda-sp; the task-mean gap is only -0.17 percentage points. Perplexity and downstream accuracy therefore reflect different magnitudes of degradation.

On 3B, Count has lower perplexity than Wanda-sp at all three budgets. Its relative differences are -1.83%, -2.58%, and -3.98% at 20%, 30%, and 50%. Task means favor Count by 0.38 and 0.09 percentage points at 20% and 30%, but favor Wanda-sp by 0.09 points at 50%. This last condition is a concrete counterexample to treating better language-model perplexity as a guarantee of better average task performance.

Every pruned condition is worse than its dense reference on both aggregate metrics. For example, at 50% removal Count's mean falls by 11.84 points on 0.5B and by 19.37 points on 3B. The best pruned 3B condition at that budget, MLP-only FLAP, still falls from 65.84% to 46.98%. Compression therefore carries a large quality cost in these models without fine-tuning.

### 5.2. Row-normalized Wanda and FLAP

On 0.5B, row normalization obtains the lowest perplexity at 30% and 50%, reaching 54.756 at 50%, compared with 56.401 for Wanda-sp and 67.561 for Count. The best task mean at 50% is instead FLAP's 41.02%, only 0.06 points above row normalization at displayed precision. These small accuracy gaps are descriptive rankings, not evidence of statistical superiority.

On 3B, the FLAP adaptation has the lowest perplexity at every budget. Its observed task means also rank first, but every lead is below two approximate unpaired standard errors (Section 5.4). At 30%, it reaches 15.199 perplexity and 55.98% mean accuracy, compared with Count's 16.524 and 54.91%. Both selection and compensation may contribute; this experiment does not separate them.
''')
pages.append(r'''### 5.3. The Count-versus-sum effect changes with checkpoint

Figure 1 compares Count with Wanda-sp, using Wanda-sp as the relative-perplexity denominator. Connecting observed budgets is a visual guide, not a measurement at intermediate rates.

![Figure 1. Count minus Wanda-sp at matched widths. Negative PPL differences and positive task-mean differences favor Count. Bottom bars show ±1 approximate unpaired SE derived from per-task harness errors: benchmark-sample noise only, excluding calibration variation. PPL has no bars because per-window losses were not saved.](figures/count_vs_wanda_sp.png){width=6.15in}

Count's relative perplexity disadvantage grows with removal on 0.5B, while its advantage grows on 3B. Task-mean differences remain below 0.7 percentage points: the largest magnitude is -0.68 points at 0.5B/30%, compared with +0.09 at 3B/30%. The ranking is checkpoint-dependent, with no consistent benefit from binary voting.

Row normalization improves 0.5B perplexity over Wanda-sp at the two larger budgets, while Count remains worse than both continuous alternatives. On 3B, Count has lower perplexity than both at every budget. With these variants and one draw, neither row scaling nor binarization can be assigned sole responsibility.

### 5.4. Individual tasks and uncertainty

Appendix A retains every task score. On 0.5B, BoolQ remains near the recorded majority-label baseline under most conditions, while HellaSwag and ARC-Easy degrade markedly. At 50%, Count scores 31.72% and 34.43% on the latter tasks versus dense scores of 52.13% and 58.75%. At 3B/20%, Count exceeds Wanda-sp on BoolQ but scores lower on HellaSwag and WinoGrande. The equal-weight mean balances these tradeoffs.

Across the 26 recorded conditions, the seven-task mean has a supplied standard error of 0.46-0.49 percentage points. Using $SE_{A-B}=\sqrt{SE_A^2+SE_B^2}$ gives an approximate unpaired difference SE of 0.65-0.69 points for the 36 within-model, within-budget pruned-method comparisons. None reaches 2 SE. The largest gap is FLAP minus row normalization at 3B/20%: 1.33 points ($z=1.95$). The largest Count/Wanda-sp gap is 1.02 SE (rounded).

These errors describe benchmark-sample noise, not calibration-draw variability; FLAP errors use rounded accuracies. Shared examples make comparisons paired. The unpaired approximation is conservative when paired errors have nonnegative covariance, but covariance and per-example predictions are unavailable. It is a descriptive scale, not a paired significance test or evidence of equivalence.
''')
pages.append(r'''### 5.5. What the discarded connections reveal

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
''')
pages.append(r'''## 6. Discussion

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
''')
# References are filled from a verified, numbered file maintained alongside this builder.
refs=(OUT/'references.md').read_text() if (OUT/'references.md').exists() else '# References\n\nReferences pending verification.'
pages.append(refs)
pages.append(r'''# Appendix A. Complete per-task results

**Table A1. Qwen2.5-0.5B, all 13 conditions.** All entries except removal $r$ are percentages. BQ = BoolQ; HS = HellaSwag; WG = WinoGrande; AE/AC = ARC-Easy/Challenge. BoolQ and WinoGrande use accuracy; the other tasks use normalized accuracy. Mean weights the seven tasks equally. Values are rounded only for display; FLAP's printed mean is preserved.

'''+tasks_table(models[0])+r'''

**Table A2. Qwen2.5-3B, all 13 conditions.** Abbreviations, metrics, and rounding match Table A1. The two tables contain 26 distinct model-selector-budget conditions exactly once.

'''+tasks_table(models[1])+r'''

The machine-readable `results/COE749_results_26_runs.csv` retains source precision and a `metric_source` field for every row. Values measured for non-FLAP methods come from the original 20-row journal. The six FLAP rows come from notebook cell D.2d and are not additional entries in that journal. Averages of rounded appendix values can differ slightly from the printed mean.
''')
pages.append(r'''# Appendix B. Evaluation definitions and uncertainty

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
''')
pages.append(r'''# Appendix C. Reproduction and artifact map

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
''')
md=PB.join(pages).replace('\u2011','-').replace('\u2013','-').replace('\u2014','-')
(OUT/'manuscript.md').write_text(md)
subprocess.run(['pandoc',str(OUT/'manuscript.md'),'--from','markdown+raw_attribute+tex_math_dollars','--reference-doc',str(OUT/'reference.docx'),'--resource-path',str(OUT),'-o',str(OUT/'COE749_Final_Paper_Draft.docx')],check=True)
doc=Document(OUT/'COE749_Final_Paper_Draft.docx')
doc.paragraphs[0].style=doc.styles['Title']
for st in doc.styles:
 if st.type in (1,2):
  st.font.name='Times New Roman'
  if st.element.rPr is not None and st.element.rPr.rFonts is not None:
   for attr in ['asciiTheme','hAnsiTheme','eastAsiaTheme','cstheme']:
    st.element.rPr.rFonts.attrib.pop(qn('w:'+attr),None)
# Rebuild Pandoc tables with python-docx-native table properties for portability.
for old in list(doc.tables):
 new=doc.add_table(rows=len(old.rows),cols=len(old.columns))
 new.style='Table Grid'
 for i,rr in enumerate(old.rows):
  for j,cc in enumerate(rr.cells):
   nc=new.cell(i,j)
   for child in list(nc._tc):
    if child.tag!=qn('w:tcPr'):nc._tc.remove(child)
   for child in list(cc._tc):
    if child.tag!=qn('w:tcPr'):nc._tc.append(copy.deepcopy(child))
   for p in nc.paragraphs:p.style=doc.styles['Normal']
 old._tbl.addprevious(new._tbl)
 old._tbl.getparent().remove(old._tbl)

# Convert page-break runs to break-before paragraphs to avoid blank overflow pages.
pending=False
for el in list(doc.element.body):
 if el.tag==qn('w:p') and el.xpath('./w:r/w:br[@w:type="page"]'):
  doc.element.body.remove(el);pending=True
 elif pending and el.tag==qn('w:p'):
  pp=el.get_or_add_pPr();br=OxmlElement('w:pageBreakBefore');pp.append(br);pending=False
# Keep narrative paragraphs flowing and make wide numerical tables readable.

image_index=0
for p in doc.paragraphs:
 if p.style.name in ['Normal','Body Text','First Paragraph']:
  p.paragraph_format.widow_control=True
 if p._p.pPr is not None and p._p.pPr.numPr is not None:
  p._p.pPr.remove(p._p.pPr.numPr);p.style=doc.styles['List Bullet']
 if p._p.xpath('.//w:drawing'):
  p.paragraph_format.space_before=Pt(10)
  image_index+=1
  if image_index==2:
   spacer=p.insert_paragraph_before()
   spacer.paragraph_format.space_before=Pt(0);spacer.paragraph_format.space_after=Pt(0)
   spacer.paragraph_format.line_spacing=Pt(10);spacer.add_run().font.size=Pt(1)
   spacer.paragraph_format.keep_with_next=True

 if p.text.startswith('Table ') or re.match(r'^Figure \d+\.',p.text) or p.style.name in ['Image Caption','Caption']:
  p.paragraph_format.space_after=Pt(4);p.paragraph_format.line_spacing=1
  for run in p.runs:run.font.size=Pt(9.5)

for t in doc.tables:
 t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
 n=len(t.columns); widths=([1.2,.4]+[.64]*8) if n==10 else None
 if n==5: widths=[.85,1.5,1.5,1.5,1.5]
 if n==6: widths=[1.05,1.0,1.05,1.05,1.05,1.5]
 if n==3: widths=[1.1,2.8,2.8]
 if n==2: widths=[2.3,4.5]
 if widths:
  for col,width in zip(t.columns,widths):col.width=Inches(width)
 for ridx,tr in enumerate(t.rows):
  trPr=tr._tr.get_or_add_trPr();avoid=OxmlElement('w:cantSplit');trPr.append(avoid)
  if ridx==0:
   repeat=OxmlElement('w:tblHeader');trPr.append(repeat)
  for cidx,cell in enumerate(tr.cells):
   if widths:cell.width=Inches(widths[cidx])
   cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
   for p in cell.paragraphs:
    p.paragraph_format.space_before=Pt(2);p.paragraph_format.space_after=Pt(2);p.paragraph_format.line_spacing=1
    if n==10 and cidx>=1:p.alignment=WD_ALIGN_PARAGRAPH.RIGHT
    for r in p.runs:r.font.name='Times New Roman';r.font.size=Pt(8.2 if n==10 else 9.2);r.bold=ridx==0
   tcPr=cell._tc.get_or_add_tcPr();shd=OxmlElement('w:shd');shd.set(qn('w:fill'),'E9EDF1' if ridx==0 else ('F7F8FA' if ridx%2==0 else 'FFFFFF'));tcPr.append(shd)
   margins=OxmlElement('w:tcMar')
   for side in ['top','left','bottom','right']:
    el=OxmlElement('w:'+side);el.set(qn('w:w'),'55');el.set(qn('w:type'),'dxa');margins.append(el)
   tcPr.append(margins)
# Borderless symmetric cells preserve display math and align every number at the right margin.
for number,mp in enumerate(list(doc.element.body.xpath('.//m:oMathPara')),1):
 original=mp.getparent()
 t=doc.add_table(rows=1,cols=3);t.alignment=WD_TABLE_ALIGNMENT.CENTER;t.autofit=False
 widths=[.5,5.9,.5]
 for col,width in zip(t.columns,widths):col.width=Inches(width)
 props=t._tbl.tblPr
 borders=OxmlElement('w:tblBorders')
 for edge in ['top','left','bottom','right','insideH','insideV']:
  el=OxmlElement('w:'+edge);el.set(qn('w:val'),'nil');borders.append(el)
 props.append(borders)
 for c,width in zip(t.rows[0].cells,widths):
  c.width=Inches(width);c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
  margins=OxmlElement('w:tcMar')
  for edge in ['top','left','bottom','right']:
   el=OxmlElement('w:'+edge);el.set(qn('w:w'),'0');el.set(qn('w:type'),'dxa');margins.append(el)
  c._tc.get_or_add_tcPr().append(margins)
  for pp in c.paragraphs:
   pp.style=doc.styles['Normal'];pp.paragraph_format.space_before=Pt(2);pp.paragraph_format.space_after=Pt(4)
   pp.paragraph_format.line_spacing=1
 t.cell(0,1).paragraphs[0]._p.append(copy.deepcopy(mp))
 pp=t.cell(0,2).paragraphs[0];pp.alignment=WD_ALIGN_PARAGRAPH.RIGHT
 rr=pp.add_run('('+str(number)+')');rr.font.size=Pt(11)
 avoid=OxmlElement('w:cantSplit');t.rows[0]._tr.get_or_add_trPr().append(avoid)
 original.addprevious(t._tbl);original.getparent().remove(original)
doc.core_properties.title='From Unstructured to Structured Pruning: Evaluating Wanda-Guided Neuron Selection in Language Models'
doc.core_properties.author='Mohamad Ziad Chatila';doc.core_properties.subject='COE749 research manuscript draft';doc.core_properties.comments=''
# Pandoc can add an empty comments part; remove its relationship so the final package is comment-free.
for rel_id,rel in list(doc.part.rels.items()):
 if 'comment' in rel.reltype.lower(): doc.part.drop_rel(rel_id)
assert not doc.element.body.xpath('.//w:commentRangeStart | .//w:commentRangeEnd | .//w:commentReference')
doc.save(OUT/'COE749_Final_Paper_Draft.docx')
# Evidence export used to validate captions, table coverage and display arithmetic.
assert len(D)==26 and all(D.groupby('model').size()==13)
summary={'uncertainty':{'source':'results/task_standard_errors.csv','rows':'seven_task_mean','assumption':'Unpaired difference SE = sqrt(SE_A^2 + SE_B^2); benchmark-sample noise only, not paired significance or calibration variability.','mean_standard_error_range_pp':mean_se_range,'unpaired_difference_standard_error_range_pp':diff_se_range,'pruned_pair_count':len(comparisons),'comparisons_at_or_above_two_se':sum(c['absolute_gap_over_se']>=2 for c in comparisons),'largest_absolute_gap':largest_comparison,'maximum_count_wanda_gap_over_se':max(c['absolute_gap_over_se'] for c in count_wanda_uncertainty),'count_wanda_comparisons':count_wanda_uncertainty,'all_pruned_comparisons':comparisons},'conditions':len(D),'conditions_per_model':D.groupby('model').size().to_dict(),'figures':['count_vs_wanda_sp','lost_high_scores'],'count_wanda_deltas':[]}
for model in models:
 for rate in [.2,.3,.5]:
  c,w=row(model,'count',rate),row(model,'wanda_sp',rate)
  summary['count_wanda_deltas'].append({'model':model,'r':rate,'ppl_relative_percent':100*(c.ppl/w.ppl-1),'accuracy_pp':100*(c.task_mean-w.task_mean)})
(OUT/'paper_numbers.json').write_text(json.dumps(summary,indent=2)+'\n')
print(OUT/'COE749_Final_Paper_Draft.docx')
