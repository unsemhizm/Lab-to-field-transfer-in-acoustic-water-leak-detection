"""GPU selection and seeding.

Every experiment that trains a network, extracts embeddings or fits GPU classifiers calls
:func:`require_cuda` first. There is deliberately no silent CPU fallback: on a CPU the
embedding and training steps take days instead of minutes, and a run that quietly switched
device would also not reproduce the reference numbers.
"""
from __future__ import annotations

import random
import time
from contextlib import contextmanager

import numpy as np

SEED = 42


def require_cuda():
    """Return the CUDA device or stop with a clear message."""
    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            "This experiment needs a CUDA GPU (PyTorch reports none). "
            "Install the CUDA build of PyTorch listed in environment.yml, or run it on a GPU machine."
        )
    return torch.device("cuda:0")


def describe_gpu() -> str:
    import torch

    return f"{torch.cuda.get_device_name(0)} | PyTorch {torch.__version__} | CUDA {torch.version.cuda}"


def seed_everything(seed: int = SEED, cudnn_benchmark: bool | None = None) -> None:
    """Seed Python, NumPy and PyTorch (CPU and all GPUs)."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if cudnn_benchmark is not None:
        torch.backends.cudnn.benchmark = cudnn_benchmark


@contextmanager
def timed(label: str):
    t0 = time.time()
    print(f"[start] {label}", flush=True)
    yield
    print(f"[done]  {label} ({time.time() - t0:.1f} s)", flush=True)
