"""Measure covariance distortion on the synthetic rows, without fitting classifiers."""
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from threadpoolctl import threadpool_limits

from bass import CovarianceSubsetSMOTE, DiscriminativeSubsetSMOTE
from .covariance import Shuffled
from .run import BASELINES, ROOT, tasks, training_folds


def run():
    results = []
    methods = BASELINES[1:] + [
        ("Discriminative", DiscriminativeSubsetSMOTE),
        ("RandomOver", RandomOverSampler), ("Shuffled", Shuffled),
        ("Covariance", CovarianceSubsetSMOTE),
    ]
    with threadpool_limits(limits=1):
        for name, X, y in tasks():
            for repeat, fold, seed, tr, te, train, test in training_folds(X, y):
                target = train[y[tr]]
                reference = np.cov(target.T)
                for method, sampler in methods:
                    rows, labels = sampler(random_state=seed).fit_resample(train, y[tr])
                    assert labels[len(train):].all()
                    synthetic = rows[len(train):]
                    drift = np.linalg.norm(np.cov(synthetic.T) - reference) / np.linalg.norm(reference)
                    results.append(dict(dataset=name, repeat=repeat, fold=fold,
                                        method=method, drift=drift))
    pd.DataFrame(results).to_csv(ROOT / "geometry.csv", index=False)


if __name__ == "__main__":
    run()
