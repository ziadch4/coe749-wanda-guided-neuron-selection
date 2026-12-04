"""C4 calibration samples: draw once, save the identifiers, reuse everywhere.

Each sample is a window of `seqlen` tokens taken from a random English C4
training document containing at least `seqlen` tokens. We save the document
row index, its URL, the token offset, and the token ids themselves, so a later
session rebuilds the exact same batch without re-downloading anything.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import torch

from .config import atomic_json, atomic_torch_save


# Last upstream commit modifying this exact English training shard.
C4_REVISION = "aa4cb21bdc20c67bec1d96093b307ff3ccc3db08"
C4_SHARD = "en/c4-train.00000-of-01024.json.gz"


def load_c4_shard():
    from datasets import load_dataset

    from huggingface_hub import hf_hub_download

    shard_path = hf_hub_download("allenai/c4", C4_SHARD, repo_type="dataset", revision=C4_REVISION)
    return load_dataset("json", data_files={"train": shard_path}, split="train")


def draw_samples(tok, nsamples: int, seqlen: int, seed: int, dataset=None,
                 max_tries: int = 200_000):
    """Return (input_ids [nsamples, seqlen] long tensor, list of sample records)."""
    data = dataset if dataset is not None else load_c4_shard()
    rng = random.Random(seed)
    ids, records = [], []
    tries = 0
    while len(ids) < nsamples:
        tries += 1
        if tries > max_tries:
            raise RuntimeError("could not find enough long documents; lower seqlen")
        row = rng.randrange(len(data))
        document = data[row]
        enc = tok(document["text"], add_special_tokens=False, return_tensors="pt").input_ids[0]
        if enc.numel() < seqlen:
            continue
        offset = rng.randint(0, enc.numel() - seqlen)
        ids.append(enc[offset: offset + seqlen])
        records.append({"row": row, "url": document.get("url"), "offset": offset,
                        "doc_tokens": int(enc.numel())})
    return torch.stack(ids), records


def draw_seed(base_seed: int, draw: int) -> int:
    """Separate, reproducible seed per draw."""
    return base_seed + 1000 * draw


def get_calibration(cfg, tok, dataset=None):
    """Load the saved draw for (model, draw) or create and save it."""
    d = Path(cfg.calib_dir)
    d.mkdir(parents=True, exist_ok=True)
    ids_path, meta_path = d / "input_ids.pt", d / "samples.json"
    if ids_path.exists() and meta_path.exists():
        input_ids = torch.load(ids_path)
        meta = json.loads(meta_path.read_text())
        assert input_ids.shape == (cfg.calib_nsamples, cfg.calib_seqlen), (
            f"saved draw has shape {tuple(input_ids.shape)}, config wants "
            f"({cfg.calib_nsamples}, {cfg.calib_seqlen}); use another out_root or draw"
        )
        print(f"Loaded calibration draw from {d}")
        return input_ids, meta
    seed = draw_seed(cfg.seed, cfg.calib_draw)
    input_ids, records = draw_samples(tok, cfg.calib_nsamples, cfg.calib_seqlen, seed, dataset)
    meta = {"source": f"allenai/c4 {C4_SHARD}" if dataset is None else "caller-supplied dataset",
            "dataset_revision": C4_REVISION if dataset is None else None,
            "seed": seed, "nsamples": cfg.calib_nsamples, "seqlen": cfg.calib_seqlen,
            "tokenizer": tok.name_or_path, "tokenizer_revision": cfg.revision,
            "add_special_tokens": False, "sampling_with_replacement": True, "samples": records}
    atomic_torch_save(ids_path, input_ids)
    atomic_json(meta_path, meta)
    print(f"Saved calibration draw ({cfg.calib_nsamples} x {cfg.calib_seqlen}) to {d}")
    return input_ids, meta
