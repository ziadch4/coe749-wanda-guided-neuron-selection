"""WikiText-2 perplexity.

Protocol (declare it in the report):
  * raw WikiText-2 (wikitext-2-raw-v1), lines joined with "\\n\\n"
  * tokenized once with the model's own tokenizer
  * non-overlapping windows of `seqlen` tokens; the incomplete tail is DROPPED
  * every next-token prediction inside a window is scored (seqlen - 1 per window)
  * NLL is summed over all scored tokens, divided by their count, then exponentiated
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F

from .config import WIKITEXT_REVISION
from .model_io import model_device


def load_wikitext_ids(tok, split: str = "test") -> torch.Tensor:
    from datasets import load_dataset

    data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1",
                        split=split, revision=WIKITEXT_REVISION)
    text = "\n\n".join(data["text"])
    return tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0]


def make_windows(ids: torch.Tensor, seqlen: int, max_windows: int | None = None) -> torch.Tensor:
    n = ids.numel() // seqlen                  # tail rule: drop the incomplete tail
    if max_windows is not None:
        n = min(n, max_windows)
    return ids[: n * seqlen].view(n, seqlen)


@torch.no_grad()
def window_nll(model, window: torch.Tensor, chunk: int = 512) -> tuple[float, int]:
    """Summed next-token NLL of one window and the number of scored tokens.

    The lm_head is applied in chunks so FP32 logits for a large vocabulary
    never need to exist for the whole window at once.
    """
    dev = model_device(model)
    ids = window.unsqueeze(0).to(dev)
    hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]  # [T, d]
    targets = ids[0, 1:]
    total = 0.0
    for s in range(0, targets.numel(), chunk):
        h = hidden[s: s + chunk]
        t = targets[s: s + chunk]
        h = h[: t.numel()]
        logits = model.lm_head(h).float()
        total += F.cross_entropy(logits, t, reduction="sum").item()
    return total, targets.numel()


def perplexity(model, tok, split: str = "test", seqlen: int = 2048,
               max_windows: int | None = None, ids: torch.Tensor | None = None,
               verbose: bool = True) -> dict:
    ids = load_wikitext_ids(tok, split) if ids is None else ids
    windows = make_windows(ids, seqlen, max_windows)
    assert len(windows) > 0, "no full window; lower seqlen"
    t0 = time.time()
    nll_sum, n_tok = 0.0, 0
    for i, w in enumerate(windows):
        s, n = window_nll(model, w)
        if not math.isfinite(s):
            raise ValueError(f"Non-finite loss at WikiText window {i + 1}")
        nll_sum += s
        n_tok += n
        if verbose and i % 20 == 0:
            print(f"  window {i + 1}/{len(windows)}  running ppl {math.exp(nll_sum / n_tok):.3f}")
    mean_nll = nll_sum / n_tok
    ppl = math.exp(mean_nll)
    if not math.isfinite(ppl) or ppl <= 0:
        raise ValueError(f"Invalid WikiText perplexity {ppl}")
    return {"dataset_revision": WIKITEXT_REVISION, "add_special_tokens": False, "split": split, "seqlen": seqlen, "windows": len(windows),
            "total_tokens_in_split": int(ids.numel()), "scored_tokens": n_tok,
            "mean_nll": mean_nll, "ppl": ppl,
            "seconds": round(time.time() - t0, 1)}
