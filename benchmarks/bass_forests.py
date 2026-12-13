"""Paired forest benchmark. Run from the repository root."""

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedRandomForestClassifier
from imblearn.over_sampling import RandomOverSampler, SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from bass import SubsetSMOTE, SyntheticBaggingClassifier
from .covariance import Shuffled
from .diversity import diversity
from .run import ROOT, tasks, training_folds

SAMPLERS = {"RandomOver": RandomOverSampler, "SMOTE": SMOTE,
            "Subset": SubsetSMOTE, "Shuffled": Shuffled}
N_TREES = 40


def models(train, labels, seed):
    opts = dict(n_estimators=N_TREES, random_state=seed, n_jobs=1)
    for method, weight in [("Original", None), ("Weighted", "balanced")]:
        yield method, RandomForestClassifier(class_weight=weight, **opts).fit(train, labels)
    yield "Balanced", BalancedRandomForestClassifier(
        sampling_strategy="all", replacement=True, bootstrap=False, **opts
    ).fit(train, labels)
    for name, sampler in SAMPLERS.items():
        X, y = sampler(random_state=seed).fit_resample(train, labels)
        yield name, RandomForestClassifier(**opts).fit(X, y)
        bag = SyntheticBaggingClassifier(
            synth_sampling=sampler(), base_estimator=DecisionTreeClassifier(max_features="sqrt"),
            **opts).fit(train, labels)
        assert len({p["smote"].random_state for p in bag.estimators_}) == N_TREES
        assert all(np.array_equal(cols, np.arange(train.shape[1])) for cols in bag.estimators_features_)
        yield "Tree" + name, bag


def score_fold(name, y, split):
    repeat, fold, seed, tr, te, train, test = split
    results = []
    with threadpool_limits(limits=1):
        for method, model in models(train, y[tr], seed):
            votes = np.stack([tree.predict_proba(test)[:, 1] for tree in model.estimators_])
            scores = votes.mean(axis=0)
            ap = average_precision_score(y[te], scores)
            auc = roc_auc_score(y[te], scores)
            results.append(dict(dataset=name, repeat=repeat, fold=fold, method=method,
                                ap=ap, auc=auc, **diversity(votes, y[te])))
    return results


def run(jobs=1):
    prior = pd.concat([pd.read_csv(ROOT / file) for file in ("folds.csv", "covariance.csv")])
    keys = ["dataset", "repeat", "fold", "method"]
    prior = prior[(prior.model == "RF") & prior.method.isin([*SAMPLERS, "Original", "Weighted"])]
    with threadpool_limits(limits=1):
        batches = Parallel(n_jobs=jobs, verbose=10, batch_size=1)(
            delayed(score_fold)(name, y, split)
            for name, X, y in tasks() for split in training_folds(X, y))
    results = pd.DataFrame(row for batch in batches for row in batch)
    replay = results[results.method.isin(prior.method)]
    def metrics(df):
        return df.set_index(keys)[["ap", "auc"]].sort_index()
    assert len(replay) == 900
    pd.testing.assert_frame_equal(metrics(replay), metrics(prior), atol=1e-12, rtol=0)
    results.to_csv(ROOT / "forests.csv", index=False)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=1)
    run(parser.parse_args().jobs)
