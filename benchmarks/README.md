# Does local variance help SubsetSMOTE?

[Scores and paired comparisons](results.md) · [Individual fold scores](folds.csv)

## Hypothesis

Moving along coordinates that vary most within a minority neighborhood may
produce more diverse synthetic samples while leaving locally stable features
intact. The risk is that high variance reflects noise or outliers. The primary
metric is average precision (AP) for the less frequent label. ROC AUC is
secondary. The two classifiers provide separate checks on model sensitivity.

## Methods

- **Original** fits the classifier on the original training fold.
- **SMOTE** interpolates all features.
- **Subset** uses the [merged implementation](https://github.com/myazdani/subset-smote/commit/ee4fcdfe234e1355d233a84cec5781ca26550c7b)
  with its default random subset shared by all synthetic rows in a fold.
- **LocalRandom** draws an independent random subset per anchor, reused for
  all examples generated from it. This separates the effect of changing the
  subset frequently from the effect of ranking features.
- **Adaptive** ranks coordinates separately for each anchor by variance
  across the anchor and its five nearest same-class neighbors. It interpolates
  the highest-ranked coordinates, breaking ties by column order.

All three subset methods select floor(sqrt(p)) of the p predictors. All
samplers share SMOTE's five-neighbor search in the full standardized space,
random seed, anchor and neighbor draws, interpolation weights and class targets.
Each method balances the training classes except Original. Oversampling happens
once per training fold before fitting either model. The forest does its own
ordinary bootstrapping after this step.

## Tasks and sources

| Source | Task | Positive label |
|---|---|---|
| [CSV collection](https://github.com/jbrownlee/Datasets/tree/d20fcb6402ae34e653d4513b00f39257bb37ed7f) | Ecoli | imU vs rest |
| Same | Glass | Type 7 vs rest |
| Same | Haberman | Class 2 |
| Same | Red and white wine quality, separate tasks | Quality at least 7 |
| [modeldata via rdatasets](https://pypi.org/project/rdatasets/0.2.10/) | HPC job duration | L vs rest |
| Same | Credit status | bad |
| Same | AD data | Impaired |
| [scikit-learn bundled data](https://scikit-learn.org/stable/datasets/toy_dataset.html) | Handwritten digits | 9 vs rest |
| Same | Wisconsin diagnostic breast cancer | Malignant (0) |

No artificial class thinning. The CSV snapshot is pinned and checked by SHA-256.
For modeldata we remove row names and retain only numeric predictors. This
drops categorical information. Some numeric predictors are discrete and
interpolation can give them fractional values.

## Evaluation

We repeat stratified five-fold cross-validation with seeds 42, 137 and 2026.
Where feature vectors repeat, we use StratifiedGroupKFold with identical
predictor vectors grouped together. Splits are by row otherwise. They do not
test transfer across time, sites or unseen subjects. Median imputation and
standardization are fitted inside each training fold. Validation prevalence
is left intact. Each fold uses seed 100 times the split seed plus its zero-based
fold number. Models use scikit-learn defaults except for 40 trees and a fixed
seed for random forests and 2,000 maximum iterations for logistic regression.

Average scores across the 15 folds within each task, then equally across
tasks. Wins, ties and losses compare unrounded task means. The descriptive
95% percentile intervals resample ten paired task differences with replacement
20,000 times (seed 42). The folds overlap and are never treated as independent.
The tasks are a convenience sample, the two wine datasets are related, and
some validation folds have very few positives. Interpret intervals as a
sensitivity check on this panel. No hyperparameter search or independent
confirmatory test set was used.

## Reproduction

From the repository root in a Python 3.12 environment, run

```sh
python -m pip install -r benchmarks/requirements.txt -e .
python -m benchmarks.run
python -m benchmarks.summarize > benchmarks/results.md
```

The first run needs network access for the five CSV files. They can also
be placed in `benchmarks/raw/` using the filenames in `run.py`.

## Follow-up experiment on class separation

[Six-method results and movement counts](comparison.md) · [New fold scores](discriminative.csv)

The hypothesis is that preserving locally class-separating features protects
the minority signal during interpolation. For each anchor we use its five
same-class SMOTE neighbors plus the anchor as group A, and the five nearest
opposite-class training points as group B. Distances use all standardized
features. For feature j the score is

```
(mean(A_j) - mean(B_j))² / (var(A_j) + var(B_j) + 1e-12)
```

Use population variances. Interpolate the floor(sqrt(p)) lowest scores.
Rank coordinates constant within A last, breaking ties by column order.
A selected feature can still match the chosen neighbor. We count a generated
row as unchanged if all coordinates exactly equal its anchor. This counts
copies of the anchor, not every possible duplicate of a training row.

This follow-up uses the same development panel and protocol. Keep the
1,500 baseline scores intact and run 300 new classifier fits. Also replay
300 SMOTE fits and check both metrics against every saved SMOTE score to
absolute tolerance 1e-12. Only the saved SMOTE scores enter the comparison.
The results are exploratory because earlier results on these tasks informed
the new hypothesis.

After installing the dependencies above, run

```sh
python -m benchmarks.discriminative
python -m benchmarks.compare > benchmarks/comparison.md
```

## Covariance-aware follow-up

[Ten-method results](covariance-results.md) · [Additional fold scores](covariance.csv)
· [Group diagnostics](groups.csv) · [Covariance errors](geometry.csv)

The hypothesis is that moving correlated coordinates together preserves
dependencies that independent feature selection can break. Use the original
panel and seeds. The primary endpoint remains minority-class AP. This is
an exploratory comparison on previously examined datasets.

- **Covariance** estimates a Pearson correlation matrix from the training
  minority class. Complete-linkage clustering on one minus absolute correlation
  at distance 0.30 keeps all within-group absolute correlations at least 0.70.
  Constant columns remain singletons. Each anchor gets a random ordering of
  groups. Take entire groups until reaching or exceeding floor(sqrt(p))
  features. Use one interpolation weight per synthetic row, shared across its
  selected coordinates. This preserves exact affine relationships inside a
  selected group. The full distance matrix costs quadratic space in p.
- **Shuffled** permutes column membership within the partition, holding group
  sizes, order draws, interpolation weights and feature counts fixed. If all
  groups are singletons, keep the partition unchanged. This is the direct
  test of the grouping rule. The earlier LocalRandom control always selects
  exactly floor(sqrt(p)) features.
- **RandomOver** uses imbalanced-learn RandomOverSampler with replacement,
  balancing by duplicating training rows.
- **Weighted** fits each classifier with class_weight="balanced" on original
  training rows. Weights are inversely proportional to class frequencies.
  For forests the weights are calculated across the whole training fold.

The other six methods use their stored scores. The new run produces 1,200
additional classifier fits and replays 300 SMOTE fits to check both metrics
against the saved values within 1e-12. The replays are excluded from means.
Paired differences and bootstrap intervals use unrounded task means.

For each oversampler, compute the Frobenius norm of the difference between
the sample covariance of **generated rows alone** and the sample covariance
of the original minority training rows, divided by the norm of the latter.
All coordinates use the training fold's standardization. Lower values mean
the two covariance matrices are closer. Resampling original rows can score
well by construction. This metric does not measure novelty or generalization.

After installing the pinned dependencies, run from the repository root

```sh
python -m benchmarks.covariance
python -m benchmarks.geometry
python -m benchmarks.report_covariance > benchmarks/covariance-results.md
```
