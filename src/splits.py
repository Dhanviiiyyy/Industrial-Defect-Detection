"""
splits.py
================================================================================
Seeded, stratified train / validation / test index splits (NumPy only).

MVTec AD ships normal-only training images, so a supervised defect classifier
cannot be trained on `train/` alone. The benchmark instead pools all images of
a category and splits them by *stratum* (e.g. "good", "broken", "thread"), so
every defect type appears in train, validation and test, and no test image is
ever used for training, threshold selection or early stopping.
================================================================================
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class SplitIndices:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray


def stratified_split(
    strata: Sequence[str],
    test_fraction: float = 0.4,
    val_fraction: float = 0.2,
    seed: int = 42,
) -> SplitIndices:
    """
    Splits indices 0..len(strata)-1 so that each stratum is divided in the same
    proportions. `test_fraction` is taken from the whole pool; `val_fraction`
    is then taken from what remains.

    Every stratum with at least 3 items contributes at least one item to each
    split. Strata with fewer items are kept entirely in train.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0, 1)")

    strata_arr = np.asarray(strata)
    rng = np.random.default_rng(seed)
    train_idx, val_idx, test_idx = [], [], []

    for stratum in np.unique(strata_arr):
        idx = np.flatnonzero(strata_arr == stratum)
        rng.shuffle(idx)
        n = len(idx)
        if n < 3:
            train_idx.extend(idx.tolist())
            continue

        n_test = min(max(1, int(round(n * test_fraction))), n - 2)
        n_val = int(round((n - n_test) * val_fraction))
        if val_fraction > 0:
            n_val = min(max(1, n_val), n - n_test - 1)

        test_idx.extend(idx[:n_test].tolist())
        val_idx.extend(idx[n_test:n_test + n_val].tolist())
        train_idx.extend(idx[n_test + n_val:].tolist())

    return SplitIndices(
        train=np.sort(np.asarray(train_idx, dtype=int)),
        val=np.sort(np.asarray(val_idx, dtype=int)),
        test=np.sort(np.asarray(test_idx, dtype=int)),
    )
