from itertools import combinations

import numpy as np

from benchmarks.diversity import diversity


def test_matches_explicit_pairs():
    rng = np.random.default_rng(123)
    votes = rng.uniform(size=(40, 97))
    votes[:, 0] = .5
    y = rng.random(97) < .15
    metrics = diversity(votes, y)
    hard = votes > .5
    errors = hard != y
    pairs = list(combinations(range(40), 2))
    differences = np.array([hard[a] != hard[b] for a, b in pairs])
    corr = [np.corrcoef(errors[a], errors[b])[0, 1] for a, b in pairs]
    assert metrics["valid_pairs"] == 780
    np.testing.assert_allclose(metrics["disagree"], differences.mean())
    np.testing.assert_allclose(metrics["minority_disagree"], differences[:, y].mean())
    np.testing.assert_allclose(metrics["error_corr"], np.mean(corr))
    np.testing.assert_allclose(metrics["tree_error"], errors.mean())
    np.testing.assert_allclose(metrics["minority_error"], errors[:, y].mean())


def test_perfect_tree_excluded_only_from_correlation():
    y = np.array([0, 0, 1, 1])
    metrics = diversity(np.array([y, [0, 0, 0, 0], [1, 1, 1, 1]]), y)
    assert metrics["valid_pairs"] == 1
    np.testing.assert_allclose(metrics["error_corr"], -1)
    np.testing.assert_allclose(metrics["disagree"], 2 / 3)
    metrics = diversity(np.array([y, y]), y)
    assert metrics["valid_pairs"] == 0 and np.isnan(metrics["error_corr"])
    assert metrics["tree_error"] == metrics["disagree"] == 0


def test_fixed_and_redrawn_bags_match_seeds_and_bootstraps():
    from sklearn.datasets import make_classification
    from sklearn.tree import DecisionTreeClassifier
    from bass import SubsetSMOTE, SyntheticBaggingClassifier

    X, y = make_classification(n_samples=400, weights=[.8, .2], random_state=7)
    def fit(features):
        return SyntheticBaggingClassifier(
            SubsetSMOTE(synth_features=features), DecisionTreeClassifier(max_features="sqrt"),
            random_state=42, n_estimators=5).fit(X, y)

    fixed, varied = fit([0, 1, 2, 3]), fit("auto")
    np.testing.assert_array_equal(fixed.estimators_samples_, varied.estimators_samples_)
    for a, b in zip(fixed.estimators_, varied.estimators_):
        for key in ("smote", "classifier"):
            assert a[key].random_state == b[key].random_state
    assert len({tuple(p["smote"].synth_cols) for p in varied.estimators_}) > 1
    votes = np.stack([p.predict_proba(X)[:, 1] for p in varied.estimators_])
    np.testing.assert_allclose(votes.mean(axis=0), varied.predict_proba(X)[:, 1])
