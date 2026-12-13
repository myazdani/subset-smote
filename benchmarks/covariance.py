"""Evaluate new treatments, paired with the existing panel."""
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler, SMOTE
from threadpoolctl import threadpool_limits

from bass import CovarianceSubsetSMOTE
from .run import ROOT, evaluate, tasks


class Shuffled(CovarianceSubsetSMOTE):
    def _group_ids(self, groups):
        if len(np.unique(groups)) == len(groups):
            return groups
        return np.random.default_rng(self.random_state).permutation(groups)


def run():
    frozen = pd.read_csv(ROOT / "folds.csv")
    diagnostics, scores = [], []
    methods = [("Covariance", CovarianceSubsetSMOTE), ("Shuffled", Shuffled),
               ("RandomOver", RandomOverSampler), ("Weighted", None), ("SMOTE", SMOTE)]

    def audit(name, repeat, fold, method, fitted, train, y, rows):
        if not isinstance(fitted, CovarianceSubsetSMOTE):
            return
        groups, = fitted.groups_.values()
        sizes = np.bincount(groups)
        minority = train[y == 1]
        synthetic = rows[len(train):]
        gap = np.cov(synthetic.T) - np.cov(minority.T)
        diagnostics.append(dict(dataset=name, repeat=repeat, fold=fold, method=method,
                                grouped=int(sizes[sizes > 1].sum()), p=train.shape[1],
                                selected=fitted.selected_count_, generated=len(synthetic),
                                unchanged=fitted.unchanged_count_,
                                drift=np.linalg.norm(gap) / np.linalg.norm(np.cov(minority.T))))

    with threadpool_limits(limits=1):
        for name, X, y in tasks():
            print(name, flush=True)
            df = pd.DataFrame(evaluate(name, X, y, methods, audit=audit))
            replay = df[df.method == "SMOTE"].reset_index(drop=True)
            expected = frozen[(frozen.dataset == name) & (frozen.method == "SMOTE")]
            pd.testing.assert_frame_equal(replay, expected.reset_index(drop=True),
                                          atol=1e-12, rtol=0)
            scores.append(df[df.method != "SMOTE"])
            pd.concat(scores).to_csv(ROOT / "covariance.csv", index=False)
            pd.DataFrame(diagnostics).to_csv(ROOT / "groups.csv", index=False)


if __name__ == "__main__":
    run()
