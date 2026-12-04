"""Run configuration and environment recording.

Everything that defines a run lives in RunConfig, so a notebook's first cell
can set it and every later step reads from it. The config is saved next to the
outputs so a run can be rebuilt in a later Kaggle session.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import tempfile
from importlib.metadata import PackageNotFoundError, version
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

# Model ids used in the study. Pin `revision` to a commit hash once you have one.
MODELS = {
    "qwen": "Qwen/Qwen2.5-0.5B",
    "qwen3b": "Qwen/Qwen2.5-3B",
    "llama": "meta-llama/Llama-3.2-1B",
    "tinyllama": "TinyLlama/TinyLlama_v1.1",  # fallback if Llama access fails
}

WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"

SELECTORS = ("dense", "wanda_sp", "count", "rownorm")


def fingerprint(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


@contextmanager
def _atomic_file(path, mode):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(mode=mode, dir=path.parent, delete=False)
    try:
        with tmp:
            yield tmp
            tmp.flush()
            os.fsync(tmp.fileno())
        os.replace(tmp.name, path)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def atomic_json(path, data, **kwargs) -> None:
    with _atomic_file(path, "w") as handle:
        json.dump(data, handle, default=str, **kwargs)


def atomic_torch_save(path, data) -> None:
    import torch
    with _atomic_file(path, "wb") as handle:
        torch.save(data, handle)


@dataclass
class RunConfig:
    model_key: str = "qwen"
    revision: str = "main"            # replace with a commit hash for formal runs
    seed: int = 0
    selector: str = "dense"           # one of SELECTORS
    r: float = 0.0                    # fraction of MLP neurons removed per layer
    q: float | None = None            # count selector only; None means q = r
    calib_draw: int = 0               # 0 = first C4 draw, 1 = second draw, ...
    calib_nsamples: int = 128
    calib_seqlen: int = 2048
    calib_mode: str = "dense"         # "dense" or "progressive" (robustness check)
    eval_split: str = "validation"    # "validation" while piloting, "test" for final
    eval_seqlen: int = 2048
    eval_max_windows: int | None = None  # limit windows for timing/pilot runs
    task_batch_size: int = 2           # lower to 1 for long contexts on a small GPU
    dtype: str = "float16"
    out_root: str = "/kaggle/working/wgns_out"
    notes: str = ""
    extra: dict = field(default_factory=dict)

    # ---- derived values -------------------------------------------------
    @property
    def model_id(self) -> str:
        return MODELS.get(self.model_key, self.model_key)

    @property
    def q_eff(self) -> float:
        return self.r if self.q is None else self.q

    def _model_identity(self):
        return {"format": 2, "model": self.model_id, "revision": self.revision,
                "dtype": self.dtype, "seed": self.seed, "torch": package_version("torch"),
                "transformers": package_version("transformers"), "datasets": package_version("datasets")}

    def _calib_identity(self):
        return {**self._model_identity(), "draw": self.calib_draw, "nsamples": self.calib_nsamples,
                "seqlen": self.calib_seqlen, "sampling": "c4-en-first-shard-fixed-revision-raw-v1"}

    @property
    def run_name(self) -> str:
        spec = {"model": self._model_identity(), "selector": self.selector, "r": self.r,
                "eval_split": self.eval_split, "eval_seqlen": self.eval_seqlen,
                "ppl_protocol": [WIKITEXT_REVISION, "raw-double-newline-no-special-tokens-drop-tail-v1"],
                "eval_max_windows": self.eval_max_windows, "task_batch_size": self.task_batch_size}
        if self.selector == "dense":
            return f"{self.model_key}_dense_{fingerprint(spec)}"
        spec.update(calibration=self._calib_identity(), mode=self.calib_mode,
                    q=self.q_eff if self.selector == "count" else None)
        name = (f"{self.model_key}_{self.selector}_r{self.r:.2f}"
                f"_n{self.calib_nsamples}_draw{self.calib_draw}")
        if self.selector == "count" and self.q is not None and self.q != self.r:
            name += f"_q{self.q:.2f}"
        if self.calib_mode != "dense":
            name += f"_{self.calib_mode}"
        return f"{name}_{fingerprint(spec)}"

    # ---- paths -------------------------------------------------------------
    @property
    def out_dir(self) -> Path:
        return Path(self.out_root)

    @property
    def run_dir(self) -> Path:
        return self.out_dir / "runs" / self.run_name

    @property
    def calib_dir(self) -> Path:
        tag = f"{self.model_key}_n{self.calib_nsamples}_L{self.calib_seqlen}_draw{self.calib_draw}"
        return self.out_dir / "calib" / f"{tag}_{fingerprint(self._calib_identity())}"

    def make_dirs(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.calib_dir.mkdir(parents=True, exist_ok=True)

    # ---- save / load -------------------------------------------------------
    def save(self, path: Path | None = None) -> Path:
        path = Path(path or self.run_dir / "config.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(path, asdict(self), indent=2)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "RunConfig":
        return cls(**json.loads(Path(path).read_text()))

    def validate(self) -> None:
        assert self.task_batch_size > 0 and self.eval_seqlen >= 2
        assert self.eval_max_windows is None or self.eval_max_windows > 0
        assert self.selector in SELECTORS, f"unknown selector {self.selector}"
        assert 0.0 <= self.r < 1.0, "r must be in [0, 1)"
        assert 0.0 <= self.q_eff < 1.0, "q must be in [0, 1)"
        if self.selector == "dense":
            assert self.r == 0.0, "dense runs must use r = 0"
        assert self.eval_split in ("validation", "test")
        assert self.calib_mode in ("dense", "progressive")


def n_remove(r: float, m: int) -> int:
    """floor(r * m), guarded against float error such as 0.3 * 10 = 2.9999."""
    return int(math.floor(r * m + 1e-9))


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def environment_info() -> dict:
    """GPU model and library versions, saved with every run."""
    import torch
    import transformers

    info = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "kaggle": "KAGGLE_KERNEL_RUN_TYPE" in os.environ,
    }
    for pkg in ("datasets", "lm_eval", "accelerate"):
        info[pkg] = package_version(pkg)
    return info
