"""Run from the repository root with python -m benchmarks.run."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from rdatasets import data
from sklearn.datasets import load_breast_cancer, load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from bass import AdaptiveSubsetSMOTE, SubsetSMOTE

ROOT = Path(__file__).parent
CACHE = ROOT / "raw"
SOURCE = "https://raw.githubusercontent.com/jbrownlee/Datasets/d20fcb6402ae34e653d4513b00f39257bb37ed7f/"
HASHES = {
    "ecoli.csv": "26836c66779f5ce2b0c4d21c0667dcfb89f2a408e3cdac7e38dbc63e0abd5691",
    "glass.csv": "1b7039aa2d617c1827e790b55d45ac138dce06b5f2a3fb6c25f2f135b59ad2d0",
    "haberman.csv": "b4b7a32586a5668f9f4d6dc8be9d1bc8cd4822523affb1f6b5bfc350681ef3e2",
    "winequality-red.csv": "c9614512e980f1cbd221c796daa97f00c4898c3cd1716863abac60f6cd1a522e",
    "winequality-white.csv": "659d419fff887f225bf977d20520bb64a64cae203e460087f809721d4430ba27",
}


class LocalRandom(AdaptiveSubsetSMOTE):
    """Ablation with independent random subsets per anchor."""

    def _local_columns(self, X, nn_num):
        rng = np.random.default_rng(self.random_state)
        return rng.random(X.shape).argsort(axis=1)[:, :int(np.sqrt(X.shape[1]))]


def tasks():
    CACHE.mkdir(exist_ok=True)
    for name, target in [("ecoli", "imU"), ("glass", 7), ("haberman", 2),
                         ("winequality-red", 7), ("winequality-white", 7)]:
        path = CACHE / (name + ".csv")
        if not path.exists():
            with urlopen(SOURCE + path.name, timeout=60) as response:
                contents = response.read()
        else:
            contents = path.read_bytes()
        if hashlib.sha256(contents).hexdigest() != HASHES[path.name]:
            raise ValueError(f"Checksum mismatch for {name}")
        path.write_bytes(contents)
        df = pd.read_csv(path, header=None)
        labels = df.pop(df.columns[-1])
        yield name, df.to_numpy(float), (labels >= target if name.startswith("wine")
                                         else labels == target).to_numpy()
    for name, label, target in [("hpc_data", "class", "L"), ("credit_data", "Status", "bad"),
                                ("ad_data", "Class", "Impaired")]:
        df = data("modeldata", name).drop(columns="rownames")
        y = df.pop(label).to_numpy() == target
        yield name, df.select_dtypes(include="number").to_numpy(float), y
    for name, loader, target in [("digits", load_digits, 9), ("wdbc", load_breast_cancer, 0)]:
        X, y = loader(return_X_y=True)
        yield name, X, y == target


BASELINES = [("Original", None), ("SMOTE", SMOTE), ("Subset", SubsetSMOTE),
             ("LocalRandom", LocalRandom), ("Adaptive", AdaptiveSubsetSMOTE)]


def training_folds(X, y):
    groups = np.unique(X, axis=0, return_inverse=True)[1].ravel()
    for repeat, split_seed in enumerate([42, 137, 2026]):
        if len(np.unique(groups)) < len(y):
            folds = StratifiedGroupKFold(5, shuffle=True, random_state=split_seed).split(X, y, groups)
        else:
            folds = StratifiedKFold(5, shuffle=True, random_state=split_seed).split(X, y)
        for fold, (tr, te) in enumerate(folds):
            seed = 100 * split_seed + fold
            assert not np.intersect1d(groups[tr], groups[te]).size
            assert 0 < y[te].sum() < len(te)
            prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
            train = prep.fit_transform(X[tr])
            test = prep.transform(X[te])
            yield repeat, fold, seed, tr, te, train, test


def evaluate(name, X, y, methods=BASELINES, diagnostics=None, audit=None):
    for repeat, fold, seed, tr, te, train, test in training_folds(X, y):
        for method, sampler in methods:
            rows, labels = train, y[tr]
            if sampler:
                fitted = sampler(random_state=seed)
                rows, labels = fitted.fit_resample(rows, labels)
                if audit is not None:
                    audit(name, repeat, fold, method, fitted, train, y[tr], rows)
                if diagnostics is not None and hasattr(fitted, "unchanged_count_"):
                    diagnostics.append(dict(dataset=name, repeat=repeat, fold=fold,
                                            generated=fitted.generated_count_,
                                            unchanged=fitted.unchanged_count_))
            for model, estimator in [
                ("LR", LogisticRegression(max_iter=2000)),
                ("RF", RandomForestClassifier(n_estimators=40, random_state=seed, n_jobs=1)),
            ]:
                if method == "Weighted":
                    estimator.set_params(class_weight="balanced")
                scores = estimator.fit(rows, labels).predict_proba(test)[:, 1]
                yield dict(dataset=name, n=len(y), p=X.shape[1], positives=y.sum(),
                           repeat=repeat, fold=fold, test_pos=y[te].sum(), model=model,
                           method=method, ap=average_precision_score(y[te], scores),
                           auc=roc_auc_score(y[te], scores))


if __name__ == "__main__":
    results = []
    with threadpool_limits(limits=1):
        for name, X, y in tasks():
            print(name, X.shape, y.sum(), flush=True)
            results.extend(evaluate(name, X, y))
            pd.DataFrame(results).to_csv(ROOT / "folds.csv", index=False)
