"""Wanda-guided neuron selection (COE749).

Modules, in pipeline order:
  config       RunConfig, seeds, environment record
  selectors    wanda_sp / count / rownorm on a score matrix (pure tensors)
  toy_check    slide 6-8 example
  model_io     load model/tokenizer, reach MLP blocks, parameter counts
  calib_data   C4 calibration draw (saved and reused)
  activations  down_proj input norms via hooks
  pruning      per-layer plans and physical removal
  verify       the three checks before scaling up
  eval_ppl     WikiText-2 perplexity
  eval_tasks   zero-shot tasks through lm-eval
  diagnostics  lost high-score connections, overlap across draws
  results      results.jsonl rows and table
  run          one condition end to end, with caching
"""

__version__ = "1.1.0"
