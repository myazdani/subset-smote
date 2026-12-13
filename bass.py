"""SubsetSMOTE and synthetic bagging. Mehrdad Yazdani, MIT."""

from numbers import Integral, Real

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from scipy import sparse
from sklearn.base import BaseEstimator
from sklearn.ensemble import BaggingClassifier
from sklearn.neighbors import NearestNeighbors
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import check_random_state, resample
from sklearn.utils.validation import check_X_y


def _fraction(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 < value <= 1:
        raise ValueError(f"{name} must be a fraction in (0, 1].")
    return value


def _indices(value, width):
    cols = np.asarray(value)
    if (cols.ndim != 1 or (cols.size and cols.dtype.kind not in "iu")
            or np.any(cols < 0) or np.any(cols >= width)
            or np.unique(cols).size != cols.size):
        raise ValueError("Expected unique, zero-based column indices in range.")
    return cols.astype(int)


class RandomSampler(BaseEstimator):
    """Draw a stratified fraction of rows, optionally with replacement."""

    def __init__(self, ratio="auto", return_indices=False, random_state=None,
                 replacement=False):
        self.ratio = ratio
        self.return_indices = return_indices
        self.random_state = random_state
        self.replacement = replacement

    def fit_resample(self, X, y):
        X, y = check_X_y(X, y, accept_sparse=("csr", "csc"))
        fraction = 1 if self.ratio == "auto" else _fraction(self.ratio, "ratio")
        ids = np.arange(len(y))
        if fraction < 1 or self.replacement:
            ids = resample(ids, replace=self.replacement, stratify=y,
                           n_samples=int(len(y) * fraction),
                           random_state=self.random_state)
            if np.unique(y[ids]).size != np.unique(y).size:
                raise ValueError("Increase ratio to retain every class.")
        self.sample_indices_ = ids
        result = X[ids], y[ids]
        return (*result, ids) if self.return_indices else result

    fit_sample = fit_resample


class SubsetSMOTE(SMOTE):
    """Find neighbors in all columns and interpolate a subset per resampling call.

    fixed_features overrides synth_features. Both accept zero-based indices.
    synth_features also accepts a count, fraction, 'auto', 'sqrt', 'log2'
    or None (all). max_samples is a stratified fraction retained before SMOTE.
    """

    def __init__(self, fixed_features=None, synth_features="auto", max_samples=1.0,
                 *, sampling_strategy="auto", random_state=None, k_neighbors=5):
        super().__init__(sampling_strategy=sampling_strategy,
                         random_state=random_state, k_neighbors=k_neighbors)
        self.fixed_features = fixed_features
        self.synth_features = synth_features
        self.max_samples = max_samples

    def _columns(self, width):
        spec = self.synth_features
        if self.fixed_features is not None:
            return np.setdiff1d(np.arange(width), _indices(self.fixed_features, width))
        if spec is None:
            return np.arange(width)
        if isinstance(spec, str):
            if spec not in ("auto", "sqrt", "log2"):
                raise ValueError("Expected 'auto', 'sqrt' or 'log2'.")
            count = max(1, int(np.log2(width) if spec == "log2" else np.sqrt(width)))
        elif isinstance(spec, Integral):
            if isinstance(spec, bool) or not 1 <= spec <= width:
                raise ValueError("synth_features count must be between 1 and n_features.")
            count = spec
        elif isinstance(spec, Real):
            count = max(1, int(width * _fraction(spec, "synth_features")))
        else:
            return _indices(spec, width)
        rng = check_random_state(self.random_state)
        return np.sort(rng.choice(width, count, replace=False))

    def fit_resample(self, X, y, **params):
        """Return training rows followed by synthetic examples."""
        if _fraction(self.max_samples, "max_samples") < 1:
            X, y = RandomSampler(self.max_samples, random_state=self.random_state).fit_resample(X, y)
        # Integer arithmetic can truncate interpolation or wrap unsigned differences.
        X = X.astype(float) if sparse.issparse(X) else np.asarray(X, dtype=float)
        return super().fit_resample(X, y, **params)

    fit_sample = fit_resample

    def _fit_resample(self, X, y):
        self.synth_cols = self._columns(X.shape[1])
        if not self.synth_cols.size:
            raise ValueError("Select at least one feature for synthesis.")
        self.fixed_cols = np.setdiff1d(np.arange(X.shape[1]), self.synth_cols)
        return super()._fit_resample(X, y)

    def _generate_samples(self, X, nn_data, nn_num, rows, cols, steps,
                          y_type=None, y=None):
        anchors = X[rows]
        neighbors = nn_num[rows, cols]
        if sparse.issparse(X):
            mask = np.zeros(X.shape[1], dtype=bool)
            mask[self.synth_cols] = True
            delta = nn_data[neighbors] - anchors
            return anchors + delta.multiply(mask).multiply(steps)
        selected = self.synth_cols
        delta = nn_data[np.ix_(neighbors, selected)] - anchors[:, selected]
        anchors[:, selected] += steps * delta
        return anchors


class SyntheticBaggingClassifier(BaggingClassifier):
    """Fit a sampler and classifier separately inside each bag.

    ratio controls optional stratified sampling after bagging. replacement
    applies to that step only. bootstrap controls the outer draw.
    """

    def __init__(self, synth_sampling=None, base_estimator=None, n_estimators=10,
                 max_samples=1.0, max_features=1.0, bootstrap=True,
                 bootstrap_features=False, oob_score=False, warm_start=False,
                 ratio="auto", replacement=False, n_jobs=1, random_state=None,
                 verbose=0):
        super().__init__(
            n_estimators=n_estimators, max_samples=max_samples,
            max_features=max_features, bootstrap=bootstrap,
            bootstrap_features=bootstrap_features, oob_score=oob_score,
            warm_start=warm_start, n_jobs=n_jobs, random_state=random_state,
            verbose=verbose,
        )
        self.base_estimator = base_estimator
        self.ratio = ratio
        self.replacement = replacement
        self.synth_sampling = synth_sampling

    def fit(self, X, y):
        """Build the pipeline at fit time so set_params updates reach every bag."""
        sampler = self.synth_sampling
        classifier = self.base_estimator
        self.estimator = Pipeline([
            ("sampler", RandomSampler(self.ratio, replacement=self.replacement)),
            ("smote", SubsetSMOTE() if sampler is None else sampler),
            ("classifier", DecisionTreeClassifier() if classifier is None else classifier),
        ])
        return super().fit(X, y)


class AdaptiveSubsetSMOTE(SMOTE):
    """Interpolate floor(sqrt(p)) high-variance coordinates per anchor.

    Fit on scaled dense numeric data. Neighborhoods include the anchor and
    its same-class SMOTE neighbors. Ties favor lower column indices.
    """

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = False
        return tags

    def fit_resample(self, X, y, **params):
        if sparse.issparse(X):
            raise TypeError(f"{type(self).__name__} requires dense input.")
        return super().fit_resample(np.asarray(X, dtype=float), y, **params)

    fit_sample = fit_resample

    def _local_columns(self, X, nn_num):
        count = int(np.sqrt(X.shape[1]))
        # Compute centered second moments without storing an n x k x p array.
        mean = X.copy()
        m2 = np.zeros_like(X)
        for size, ids in enumerate(nn_num.T, start=2):
            points = X[ids]
            delta = points - mean
            mean += delta / size
            m2 += delta * (points - mean)
        return np.argsort(-m2, axis=1, kind="stable")[:, :count]

    def _generate_samples(self, X, nn_data, nn_num, rows, cols, steps,
                          y_type=None, y=None):
        selected = self._local_columns(X, nn_num)[rows]
        result = X[rows]
        rid = np.arange(len(rows))[:, None]
        neighbors = nn_num[rows, cols]
        delta = nn_data[neighbors[:, None], selected] - result[rid, selected]
        result[rid, selected] += steps * delta
        return result


class DiscriminativeSubsetSMOTE(AdaptiveSubsetSMOTE):
    """Preserve locally discriminative features on dense scaled binary data.

    Select the least separating movable coordinates by local Fisher score.
    The opposite-class neighborhood uses the same k as SMOTE, capped by
    available rows. Training examples are only held during resampling.
    """

    def _fit_resample(self, X, y):
        if len(np.unique(y)) != 2:
            raise ValueError("DiscriminativeSubsetSMOTE requires binary labels.")
        targets = [c for c, n in self.sampling_strategy_.items() if n]
        self.generated_count_ = self.unchanged_count_ = 0
        if not targets:
            return X.copy(), y.copy()
        if len(targets) != 1:
            raise ValueError("Specify one class to oversample.")
        self._opposite = X[y != targets[0]]
        try:
            return super()._fit_resample(X, y)
        finally:
            del self._opposite

    def _local_columns(self, X, nn_num):
        k = min(nn_num.shape[1], len(self._opposite))
        index = NearestNeighbors(n_neighbors=k).fit(self._opposite)
        other_ids = index.kneighbors(X, return_distance=False)
        same = X[np.column_stack((np.arange(len(X)), nn_num))]
        other = self._opposite[other_ids]
        gap = same.mean(axis=1) - other.mean(axis=1)
        score = gap ** 2 / (same.var(axis=1) + other.var(axis=1) + 1e-12)
        score[np.ptp(same, axis=1) == 0] = np.inf
        return np.argsort(score, axis=1, kind="stable")[:, :int(np.sqrt(X.shape[1]))]

    def _generate_samples(self, X, nn_data, nn_num, rows, cols, steps,
                          y_type=None, y=None):
        result = super()._generate_samples(X, nn_data, nn_num, rows, cols, steps,
                                           y_type, y)
        self.generated_count_ += len(rows)
        self.unchanged_count_ += int(np.all(result == X[rows], axis=1).sum())
        return result


class CovarianceSubsetSMOTE(AdaptiveSubsetSMOTE):
    """Select whole correlation clusters per anchor on dense numeric data.

    Complete linkage groups features whose pairwise absolute Pearson
    correlations are at least 0.70 within the class being synthesized.
    """

    @staticmethod
    def _clusters(X):
        from scipy.cluster.hierarchy import fcluster, linkage
        from scipy.spatial.distance import squareform

        if X.shape[1] == 1:
            return np.zeros(1, dtype=int)
        centered = X - X.mean(axis=0)
        centered[:, np.ptp(X, axis=0) == 0] = 0
        norms = np.linalg.norm(centered, axis=0)
        centered /= np.where(norms > 0, norms, 1)
        distance = np.maximum(0, 1 - np.abs(centered.T @ centered))
        tree = linkage(squareform(distance, checks=False), method="complete")
        return fcluster(tree, 1 - 0.70, criterion="distance") - 1

    def _group_ids(self, groups):
        return groups

    def _fit_resample(self, X, y):
        self.groups_ = {}
        self.generated_count_ = self.unchanged_count_ = self.selected_count_ = 0
        return super()._fit_resample(X, y)

    def _generate_samples(self, X, nn_data, nn_num, rows, cols, steps,
                          y_type=None, y=None):
        groups = self._group_ids(self._clusters(X))
        self.groups_[y_type] = groups
        sizes = np.bincount(groups)
        rng = check_random_state(self.random_state)
        # Use a separate stream from SMOTE's pair and interpolation draws.
        order = np.random.default_rng(rng.randint(2**31)).random((len(X), len(sizes))).argsort(axis=1)
        prior = np.cumsum(sizes[order], axis=1) - sizes[order]
        chosen = np.zeros_like(order, dtype=bool)
        np.put_along_axis(chosen, order, prior < int(np.sqrt(X.shape[1])), axis=1)
        mask = chosen[rows][:, groups]
        anchors = X[rows]
        delta = nn_data[nn_num[rows, cols]] - anchors
        result = anchors + steps * np.where(mask, delta, 0)
        self.generated_count_ += len(rows)
        self.selected_count_ += int(mask.sum())
        self.unchanged_count_ += int(np.all(result == anchors, axis=1).sum())
        return result
