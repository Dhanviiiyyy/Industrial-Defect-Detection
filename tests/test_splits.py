import numpy as np
import pytest

from src.splits import stratified_split

# Roughly the MVTec AD "grid" category: 264 train/good + 21 test/good, 57 defects.
GRID_STRATA = (
    ["good"] * 285 + ["bent"] * 12 + ["broken"] * 12 + ["glue"] * 11
    + ["metal_contamination"] * 11 + ["thread"] * 11
)


def test_splits_are_disjoint_and_complete():
    s = stratified_split(GRID_STRATA, test_fraction=0.4, val_fraction=0.2, seed=0)
    all_idx = np.concatenate([s.train, s.val, s.test])
    assert len(all_idx) == len(GRID_STRATA)
    assert len(np.unique(all_idx)) == len(GRID_STRATA)


def test_every_defect_type_in_every_split():
    strata = np.asarray(GRID_STRATA)
    s = stratified_split(GRID_STRATA, test_fraction=0.4, val_fraction=0.2, seed=0)
    for part in (s.train, s.val, s.test):
        assert set(strata[part]) == set(strata)


def test_proportions_per_stratum():
    strata = np.asarray(GRID_STRATA)
    s = stratified_split(GRID_STRATA, test_fraction=0.4, val_fraction=0.2, seed=0)
    for name in set(GRID_STRATA):
        n = int((strata == name).sum())
        n_test = int((strata[s.test] == name).sum())
        assert abs(n_test - 0.4 * n) <= 1


def test_seed_is_reproducible_and_changes_split():
    a = stratified_split(GRID_STRATA, seed=1)
    b = stratified_split(GRID_STRATA, seed=1)
    c = stratified_split(GRID_STRATA, seed=2)
    assert np.array_equal(a.test, b.test)
    assert not np.array_equal(a.test, c.test)


def test_tiny_strata_stay_in_train():
    s = stratified_split(["good"] * 10 + ["rare"] * 2, seed=0)
    assert set(s.train) >= {10, 11}


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1])
def test_rejects_bad_test_fraction(bad):
    with pytest.raises(ValueError):
        stratified_split(GRID_STRATA, test_fraction=bad)
