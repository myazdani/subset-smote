"""Post hoc paired test of changing the feature subset across bags."""
import argparse

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from bass import SubsetSMOTE, SyntheticBaggingClassifier
from .bass_forests import N_TREES
from .diversity import diversity
from .run import ROOT, tasks, training_folds


def fixed_fold(name, y, split):
    repeat, fold, seed, tr, te, train, test = split
    p = train.shape[1]
    # Match the once-per-fold subset and keep BASS's bootstrap and tree seeds.
    columns = np.sort(np.random.RandomState(seed).choice(p, int(np.sqrt(p)), replace=False))
    with threadpool_limits(limits=1):
        model = SyntheticBaggingClassifier(
            synth_sampling=SubsetSMOTE(synth_features=columns),
            base_estimator=DecisionTreeClassifier(max_features="sqrt"),
            n_estimators=N_TREES, random_state=seed, n_jobs=1).fit(train, y[tr])
        assert all(np.array_equal(tree["smote"].synth_cols, columns) for tree in model.estimators_)
        votes = np.stack([tree.predict_proba(test)[:, 1] for tree in model.estimators_])
        scores = votes.mean(axis=0)
        np.testing.assert_allclose(scores, model.predict_proba(test)[:, 1])
        return dict(dataset=name, repeat=repeat, fold=fold, method="FixedSubset",
                    ap=average_precision_score(y[te], scores),
                    auc=roc_auc_score(y[te], scores), **diversity(votes, y[te]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        records = Parallel(n_jobs=args.jobs)(
            delayed(fixed_fold)(name, y, split)
            for name, X, y in tasks() for split in training_folds(X, y))
    pd.DataFrame(records).to_csv(ROOT / "fixed.csv", index=False)
