# SubsetSMOTE and synthetic bagging (BASS)

SubsetSMOTE lets you choose which features SMOTE can interpolate. For example,
you can keep a group of indicator columns together while interpolating continuous
measurements. All columns still influence the nearest-neighbor search, so
consider feature scales and whether Euclidean distance makes sense for your data.

![SMOTE and SubsetSMOTE interpolation](smote-subsetsmote.jpeg)

## Install

From the repository root with Python 3.11 or newer, run
`python -m pip install .`. For the notebooks and tests, use
`python -m pip install -e '.[examples,test]'` and run `python -m pytest -q`.
The import name is still `bass`.

## Try it

Split before oversampling. During cross-validation, put the sampler inside an
imbalanced-learn pipeline so it sees only the training fold.

```python
from collections import Counter
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score
from bass import SubsetSMOTE, SyntheticBaggingClassifier

X, y = make_classification(n_samples=2000, weights=[0.95, 0.05], random_state=42)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, stratify=y, random_state=42
)
sampler = SubsetSMOTE(fixed_features=[0, 1], random_state=42)
X_balanced, y_balanced = sampler.fit_resample(X_train, y_train)
print(Counter(y_train), Counter(y_balanced))

# Start with the original training split. Each tree gets its own resampled bag.
model = SyntheticBaggingClassifier(synth_sampling=sampler, random_state=42)
model.fit(X_train, y_train)
print(average_precision_score(y_test, model.predict_proba(X_test)[:, 1]))
```

## How it works

For each synthetic row, SMOTE selects an anchor and a neighbor of the same class.
On the selected columns the result is `anchor + u * (neighbor - anchor)`, with
one uniform draw of `u` in [0, 1] per row. The other columns come from the same
anchor. This preserves their joint values but cannot enforce constraints across
fixed and interpolated columns.

| Setting | Columns to interpolate |
| --- | --- |
| `fixed_features=[0, 1]` | All except columns 0 and 1. Overrides `synth_features`. |
| `synth_features=[0, 1]` | Only columns 0 and 1 |
| `synth_features=1` | One random column |
| `synth_features=0.5` | Half the columns, rounded down with a minimum of one |
| `"auto"` (default), `"sqrt"`, `"log2"` | Square root for the first two, base-2 logarithm for the last, rounded down with a minimum of one |
| `synth_features=None` or `1.0` | All columns, equivalent to SMOTE on floating-point inputs |

Indices are zero-based. Each resampling call chooses one subset shared across
classes. Inspect `synth_cols` and `fixed_cols` afterwards. Set `random_state` to
an integer for repeatable results. Numeric inputs are converted to floating-point
arrays or sparse matrices to avoid truncating synthetic values.

- `SubsetSMOTE(max_samples=0.8)` retains a stratified 80% before computing
  class targets. Use `sampling_strategy` and `k_neighbors` as in SMOTE.
  The old `fit_sample` name remains available as an alias.
- `SyntheticBaggingClassifier` defaults to decision trees and SubsetSMOTE.
  Pass `synth_sampling=SMOTE()` from `imblearn.over_sampling` for standard SMOTE.
  The classifier's `max_samples` and `bootstrap` control the outer bag.
  Inside each bag, `ratio` optionally retains a stratified fraction (default
  `"auto"` keeps all rows). `replacement` controls this second draw.
  Column indices refer to each bag's feature order. Keep `max_features=1.0`
  and `bootstrap_features=False` when specifying original column indices.
- Each class being oversampled needs at least `k_neighbors + 1` rows in that
  training bag. For rare classes, lower `k_neighbors` or increase bag size.

## Examples

- [Visualize anchor coordinates and decision boundaries](0-toy-example-SMOTE-vs-subsetSMOTE.ipynb)
- [Compare bagging, SMOTE and SubsetSMOTE with five-fold cross-validation](1-bagged-subset-smote.ipynb)

Both examples use generated data. Evaluate on held-out data from your own
application before deciding which method to use.

## Experimental adaptive selection

`AdaptiveSubsetSMOTE` selects a separate set of features for each anchor.
It ranks features by variance within the anchor's same-class neighborhood,
then interpolates the top floor(sqrt(p)) features. Use dense numeric inputs
and scale inside the training pipeline.

```python
from imblearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from bass import AdaptiveSubsetSMOTE

model = make_pipeline(
    StandardScaler(), AdaptiveSubsetSMOTE(random_state=42), LogisticRegression()
)
```

See the [ten-task benchmark](benchmarks/README.md) and [results](benchmarks/results.md).
Across ten tasks, adaptive selection improved mean average precision over
the original SubsetSMOTE by 0.0028 with random forests and 0.0025 with logistic
regression. Its differences from standard SMOTE were within 0.0006 in both
models. All paired AP intervals included zero. Training without resampling
had the highest mean AP for both models.

### Experimental class-discriminative selection

`DiscriminativeSubsetSMOTE` accepts dense, scaled binary classification data.
It interpolates features with low local class separation. On the same ten
tasks it scored 0.6706 mean average precision for logistic regression and
0.7093 for random forests. It led the oversamplers for logistic regression
and finished last for random forests. Every paired interval included zero.
See the [six-method comparison](benchmarks/comparison.md) and
[protocol](benchmarks/README.md#follow-up-experiment-on-class-separation).

### Experimental covariance-aware selection

`CovarianceSubsetSMOTE` clusters dense numeric features separately for each
class being oversampled. It selects whole groups per anchor, so the number
of selected coordinates can exceed floor(sqrt(p)). Use training-fold scaling
and inspect `groups_` after resampling. The correlation matrix requires
quadratic space in the number of features.

See the [ten-method results](benchmarks/covariance-results.md) and
[benchmark design](benchmarks/README.md#covariance-aware-follow-up).
This rule reduced mean relative covariance error from 0.2754 for SMOTE
to 0.2029. Shuffling group membership while matching selected feature counts
gave higher mean AP for both classifiers. Unweighted training without
oversampling led both models on mean AP. The panel is exploratory.

## Per-tree oversampling and ensemble diversity

On ten tasks, BASS with a fresh SubsetSMOTE draw per tree averaged 0.7184
minority average precision, compared with 0.7098 for resampling once per
fold and 0.7172 for a standard random forest. The paired gain over the
standard forest was inconclusive. Compared with once-per-fold SubsetSMOTE,
trees disagreed more on minority examples and less overall. Their average
error correlation was nearly unchanged.

See [the forest benchmark](benchmarks/forest-results.md) and
[reproduction instructions](benchmarks/README.md#per-tree-oversampling).
