import numpy as np
import pytest
from imblearn.over_sampling import SMOTE
from scipy import sparse
from sklearn.base import clone
from sklearn.datasets import make_classification

from bass import CovarianceSubsetSMOTE


def test_signed_correlations_and_constant():
    x = np.arange(9, dtype=float) - 4
    X = np.column_stack((x, -x, x**2, np.ones(len(x))))
    ids = CovarianceSubsetSMOTE._clusters(X)
    assert ids[0] == ids[1]
    assert len(set(ids)) == 3


def test_complete_linkage_prevents_chaining():
    a = np.array([1., -1, 1, -1])
    b = np.array([1., 1, -1, -1])
    ids = CovarianceSubsetSMOTE._clusters(np.column_stack([a, a + b, b]))
    assert ids[0] != ids[2]
    assert len(set(ids)) == 2


def test_correlated_block_retains_affine_relation():
    rng = np.random.default_rng(5)
    minority = rng.normal(size=(24, 6))
    minority[:, 1] = 3 - 4 * minority[:, 0]
    # The other class should have no effect on the partition.
    X = np.vstack([minority, rng.normal(size=(100, 6))])
    y = np.arange(len(X)) < len(minority)
    model = CovarianceSubsetSMOTE(random_state=23)
    rows, labels = model.fit_resample(X, y)
    assert model.groups_[True][0] == model.groups_[True][1]
    np.testing.assert_allclose(rows[len(X):, 1], 3 - 4 * rows[len(X):, 0])
    assert model.generated_count_ == 76
    assert 2 * 76 <= model.selected_count_ <= 6 * 76
    np.testing.assert_array_equal(rows, clone(model).fit_resample(X, y)[0])
    assert np.bincount(labels).tolist() == [100, 100]


@pytest.mark.parametrize("width", [1, 4])
def test_one_cluster_recovers_smote(width):
    X = np.arange(30, dtype=float)[:, None] * np.arange(1, width + 1)
    y = np.arange(30) < 10
    model = CovarianceSubsetSMOTE(random_state=11)
    actual, _ = model.fit_resample(X, y)
    expected, _ = SMOTE(random_state=11).fit_resample(X, y)
    np.testing.assert_allclose(actual, expected)
    assert model.selected_count_ == width * 10


def test_multiclass_and_reset():
    X, y = make_classification(n_classes=3, n_informative=4, n_samples=300,
                               weights=[.6, .3, .1], random_state=5)
    model = CovarianceSubsetSMOTE(random_state=1)
    rows, labels = model.fit_resample(X, y)
    assert set(model.groups_) == {1, 2}
    model.fit_resample(rows, labels)
    assert model.groups_ == {} and model.generated_count_ == 0
    with pytest.raises(TypeError, match="dense"):
        model.fit_resample(sparse.csr_matrix(X), y)
