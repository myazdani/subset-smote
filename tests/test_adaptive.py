import numpy as np
import pytest
from imblearn.over_sampling import SMOTE
from scipy import sparse
from sklearn.base import clone
from sklearn.datasets import make_classification

from bass import AdaptiveSubsetSMOTE


def test_neighborhoods_change_selected_coordinates():
    X = np.array([[0., 0., 0.], [4., 1., 1.], [8., 8., 8.], [9., 12., 9.]])
    nn = np.array([[1], [0], [3], [2]])
    sampler = AdaptiveSubsetSMOTE(k_neighbors=1)
    np.testing.assert_array_equal(sampler._local_columns(X, nn), [[0], [0], [1], [1]])
    rows = np.array([0, 2, 2])
    result = sampler._generate_samples(X, X, nn, rows, np.zeros(3, dtype=int),
                                       np.array([[0.5], [0.25], [0.5]]))
    np.testing.assert_array_equal(result, [[2, 0, 0], [8, 9, 8], [8, 10, 8]])


def test_variance_matches_direct_calculation():
    rng = np.random.default_rng(32)
    X = rng.normal(size=(40, 17))
    nn = np.array([rng.choice(40, 5, replace=False) for _ in X])
    local = X[np.column_stack((np.arange(40), nn))]
    expected = np.argsort(-local.var(axis=1), axis=1)[:, :4]
    np.testing.assert_array_equal(AdaptiveSubsetSMOTE()._local_columns(X, nn), expected)


def test_multiclass_balancing_and_reproducibility():
    X, y = make_classification(n_samples=250, n_classes=3, n_informative=4,
                               weights=[.6, .3, .1], random_state=1)
    original = X.copy()
    sampler = AdaptiveSubsetSMOTE(random_state=4, k_neighbors=3)
    rows, labels = sampler.fit_resample(X, y)
    np.testing.assert_array_equal(X, original)
    np.testing.assert_array_equal(rows[:len(y)], original)
    np.testing.assert_array_equal(rows, clone(sampler).fit_resample(X, y)[0])
    assert np.ptp(np.bincount(labels)) == 0


def test_one_feature_matches_smote():
    X = np.arange(20).reshape(-1, 1)
    y = np.arange(20) < 7
    got, _ = AdaptiveSubsetSMOTE(random_state=7).fit_resample(X, y)
    expected, _ = SMOTE(random_state=7).fit_resample(X.astype(float), y)
    np.testing.assert_allclose(got, expected)
    with pytest.raises(TypeError, match="dense"):
        AdaptiveSubsetSMOTE().fit_resample(sparse.csr_matrix(X), y)


def test_pipeline():
    from imblearn.pipeline import make_pipeline
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    X, y = make_classification(weights=[.8, .2], random_state=3)
    sampler = AdaptiveSubsetSMOTE(random_state=42)
    assert not sampler.__sklearn_tags__().input_tags.sparse
    pipeline = make_pipeline(StandardScaler(), sampler, LogisticRegression())
    assert pipeline.fit(X, y).predict_proba(X).shape == (len(y), 2)
