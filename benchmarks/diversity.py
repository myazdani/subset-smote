"""Validation metrics for a binary ensemble."""
import numpy as np


def diversity(votes, y):
    """Rows are trees. Ties in class probabilities go to class zero."""
    y = np.asarray(y, dtype=bool)
    hard = votes > .5
    errors = (hard != y).astype(float)
    n = len(votes)
    positives = hard.sum(axis=0)
    disagreement = 2 * positives * (n - positives) / (n * (n - 1))
    centered = errors - errors.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    valid = norms > 0
    unit = centered[valid] / norms[valid, None]
    corr = (unit @ unit.T)[np.triu_indices(len(unit), 1)]
    return dict(disagree=disagreement.mean(), minority_disagree=disagreement[y].mean(),
                error_corr=corr.mean() if corr.size else np.nan, valid_pairs=corr.size,
                tree_error=errors.mean(), minority_error=errors[:, y].mean())
