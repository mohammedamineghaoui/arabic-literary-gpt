import os
from typing import Dict, Optional, Tuple

import numpy as np
import torch

BLOCK_SIZE = 128
BATCH_SIZE = 16
DEFAULT_TRAIN_PATH = os.path.join("data", "processed", "tokens_train.bin")
DEFAULT_VAL_PATH = os.path.join("data", "processed", "tokens_val.bin")

_MEMMAP_CACHE: Dict[str, np.memmap] = {}


def _get_memmap(path: str) -> np.memmap:
    """Open and cache a read-only uint32 token memmap."""
    abs_path = os.path.abspath(path)
    if abs_path not in _MEMMAP_CACHE:
        if not os.path.exists(abs_path):
            raise FileNotFoundError(
                f"Token file not found: {path}. Run prepare_data.py first."
            )
        _MEMMAP_CACHE[abs_path] = np.memmap(abs_path, dtype=np.uint32, mode="r")
    return _MEMMAP_CACHE[abs_path]


def get_dataset_stats(
    train_path: str = DEFAULT_TRAIN_PATH,
    val_path: str = DEFAULT_VAL_PATH,
) -> Dict[str, int]:
    """Return token counts for train and validation splits."""
    return {
        "train_tokens": len(_get_memmap(train_path)),
        "val_tokens": len(_get_memmap(val_path)),
    }


def get_batch(
    split_name: str,
    block_size: int = BLOCK_SIZE,
    batch_size: int = BATCH_SIZE,
    train_path: str = DEFAULT_TRAIN_PATH,
    val_path: str = DEFAULT_VAL_PATH,
    device: Optional[torch.device] = None,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample a batch of (input, target) sequences from train or val tokens."""
    if split_name == "train":
        source = _get_memmap(train_path)
    elif split_name == "val":
        source = _get_memmap(val_path)
    else:
        raise ValueError(f"split_name must be 'train' or 'val', got {split_name!r}")

    if len(source) <= block_size:
        raise ValueError(
            f"Not enough tokens in {split_name} split ({len(source)}) "
            f"for block_size={block_size}."
        )

    max_start = len(source) - block_size
    if rng is not None:
        indices = rng.integers(0, max_start, size=batch_size)
    else:
        indices = np.random.randint(0, max_start, size=batch_size)
    offsets = indices[:, None] + np.arange(block_size, dtype=np.int64)

    x_np = source[offsets].astype(np.int64)
    y_np = source[offsets + 1].astype(np.int64)

    x = torch.from_numpy(x_np)
    y = torch.from_numpy(y_np)

    if device is not None:
        if device.type == "cuda":
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
        else:
            x = x.to(device)
            y = y.to(device)

    return x, y


if __name__ == "__main__":
    stats = get_dataset_stats()
    x, y = get_batch("train")

    print("========== DATASET TEST ==========")
    print("Training tokens:", f"{stats['train_tokens']:,}")
    print("Validation tokens:", f"{stats['val_tokens']:,}")
    print("Input shape:", x.shape)
    print("Target shape:", y.shape)
