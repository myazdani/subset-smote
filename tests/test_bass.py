import numpy as np
import pytest
from imblearn.over_sampling import SMOTE
from scipy import sparse
from sklearn.base import clone
from sklearn.datasets import make_classification

from bass import RandomSampler, SubsetSMOTE, SyntheticBaggingClassifier


@pytest.fixture
def data():
    return make_classification(n_samples=600, n_features=9, n_classes=3, n_informative=4,
                               weights=[0.65, 0.2, 0.15], random_state=12)


@pytest.mark.parametrize("spec,count", [
    ("auto", 3), ("sqrt", 3), ("log2", 3), (0.5, 4), (0.01, 1),
    (2, 2), (None, 9), ([1, 3], 2), (np.array([4, 8]), 2),
])
def test_repeatable_selection(data, spec, count):
    sampler = SubsetSMOTE(synth_features=spec, random_state=7, k_neighbors=2)
    X, y = sampler.fit_resample(*data)
    assert np.ptp(np.unique(y, return_counts=True)[1]) == 0
    assert len(sampler.synth_cols) == count
    assert not np.intersect1d(sampler.synth_cols, sampler.fixed_cols).size
    np.testing.assert_array_equal(X, clone(sampler).fit_sample(*data)[0])


@pytest.mark.parametrize("matrix", [np.asarray, sparse.csr_matrix, sparse.csc_matrix])
def test_anchor_and_parity(data, matrix):
    X, y = data
    full, labels = SMOTE(random_state=8).fit_resample(matrix(X), y)
    sampler = SubsetSMOTE(synth_features=1.0, random_state=8)
    actual, result = sampler.fit_resample(matrix(X), y)
    np.testing.assert_array_equal(result, labels)
    if sparse.issparse(full):
        assert sparse.issparse(actual)
        full, actual = full.toarray(), actual.toarray()
    np.testing.assert_allclose(actual, full)

    sampler.set_params(fixed_features=[0, 3])
    subset, result = sampler.fit_resample(matrix(X), y)
    if sparse.issparse(subset):
        subset = subset.toarray()
    np.testing.assert_array_equal(sampler.fixed_cols, [0, 3])
    np.testing.assert_allclose(subset[:, sampler.synth_cols], full[:, sampler.synth_cols])
    originals = set(zip(y, X[:, 0], X[:, 3]))
    assert set(zip(result, subset[:, 0], subset[:, 3])) <= originals


@pytest.mark.parametrize("spec", [0, 10, True, -0.1, 1.5, "bogus", [], [0, 0], [9], [-1], [1.5]])
def test_invalid_features(data, spec):
    with pytest.raises(ValueError):
        SubsetSMOTE(synth_features=spec).fit_resample(*data)


def test_integer_interpolation():
    X = np.array([[1, 0], [2, 1], [3, 2], [4, 3], [5, 4]], dtype=np.uint8)
    sampler = SubsetSMOTE(synth_features=[1], k_neighbors=1, random_state=1)
    rows, _ = sampler.fit_resample(X, [1, 1, 0, 0, 0])
    assert rows[-1, 0] in (1, 2)
    assert 0 < rows[-1, 1] < 1


def test_stratification(data):
    X, y = data
    subset, labels, ids = RandomSampler(0.5, True, 1).fit_resample(X, y)
    np.testing.assert_array_equal(subset, X[ids])
    assert len(ids) == len(set(ids)) == 300
    sampler = SubsetSMOTE(max_samples=0.5, random_state=1)
    rows, target = sampler.fit_resample(X, y)
    np.testing.assert_array_equal(rows[:300], subset)
    assert len(target) == 3 * max(np.bincount(labels))


@pytest.mark.parametrize("sampler", [None, SMOTE()])
def test_bagging(data, sampler):
    X, y = data
    model = SyntheticBaggingClassifier(synth_sampling=sampler, n_estimators=3,
                                        ratio=0.8, replacement=True, random_state=4)
    model.fit(X, y)
    np.testing.assert_allclose(model.predict_proba(X), clone(model).fit(X, y).predict_proba(X))
    for pipeline in model.estimators_:
        ids = pipeline["sampler"].sample_indices_
        assert len(set(ids)) < len(ids) == 480
        assert pipeline["smote"].sampling_strategy_
        counts = pipeline["classifier"].tree_.value[0, 0]
        np.testing.assert_allclose(counts, np.repeat(counts.mean(), 3))
