import numpy as np
import pytest
from sklearn.base import clone
from sklearn.datasets import make_classification

from bass import DiscriminativeSubsetSMOTE


def test_protects_separating_feature_and_skips_constant():
    # First coordinate separates classes, second has identical distributions,
    # third is constant. The second coordinate should be the only one moved.
    X = np.array([[0, 0, 5], [1, 2, 5], [10, 1, 5], [11, 1, 5], [12, 1, 5]])
    y = np.array(["rare"] * 2 + ["common"] * 3)
    sampler = DiscriminativeSubsetSMOTE(k_neighbors=1, random_state=10)
    rows, labels = sampler.fit_resample(X, y)
    assert labels[-1] == "rare"
    assert rows[-1, 0] in (0, 1) and rows[-1, 2] == 5
    assert 0 < rows[-1, 1] < 2
    assert sampler.unchanged_count_ == 0
    assert not hasattr(sampler, "_opposite")


def test_class_labels_control_selection():
    def generate(opposite):
        X = np.array([[0, 0], [2, 2]] + [opposite] * 3)
        model = DiscriminativeSubsetSMOTE(k_neighbors=1, random_state=7)
        rows, _ = model.fit_resample(X, [1, 1, 0, 0, 0])
        return rows[-1]

    a = generate([1, 10])
    b = generate([10, 1])
    assert 0 < a[0] < 2 and a[1] in (0, 2)
    np.testing.assert_allclose(a, b[::-1])


def test_reproducible_strategy_and_counters():
    X, y = make_classification(n_samples=100, weights=[.8, .2], flip_y=0, random_state=4)
    sampler = DiscriminativeSubsetSMOTE(random_state=42, sampling_strategy={1: 40})
    rows, labels = sampler.fit_resample(X, y)
    np.testing.assert_array_equal(rows, clone(sampler).fit_sample(X, y)[0])
    assert sampler.generated_count_ == 20
    assert np.bincount(labels).tolist() == [80, 40]
    sampler.fit_resample(rows, labels)
    assert sampler.generated_count_ == sampler.unchanged_count_ == 0


def test_duplicates_and_multiclass():
    model = DiscriminativeSubsetSMOTE(k_neighbors=1)
    X = np.zeros((6, 4))
    model.fit_resample(X, [0, 0, 0, 0, 1, 1])
    assert model.generated_count_ == model.unchanged_count_ == 2
    with pytest.raises(ValueError, match="binary"):
        model.fit_resample(X, [0, 0, 0, 1, 1, 2])
