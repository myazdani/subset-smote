"""Generate forest results from saved fold summaries."""
import numpy as np
import pandas as pd

from .summarize import ROOT, table

BASE = ["Original", "Weighted", "Balanced"]
ONCE = ["RandomOver", "SMOTE", "Subset", "Shuffled"]
TREE = ["Tree" + m for m in ONCE]
ORDER = BASE + TREE + ONCE + ["FixedSubset"]


def report():
    df = pd.concat([pd.read_csv(ROOT / f) for f in ("forests.csv", "fixed.csv")])
    assert len(df) == 1800 and set(df.method) == set(ORDER)
    assert not df.duplicated(["dataset", "repeat", "fold", "method"]).any()
    assert df.groupby(["dataset", "method"]).size().eq(15).all()
    assert df.valid_pairs.between(1, 780).all() and df.notna().all().all()
    df["both_miss"] = df.minority_error - .5 * df.minority_disagree
    scores = df.groupby(["dataset", "method"]).mean(numeric_only=True)
    print("# Per-tree oversampling and forest diversity\n")
    print("[Design and metric definitions](README.md#per-tree-oversampling) · "
          "[Raw validation scores](forests.csv)\n")
    print("Each method has 150 validation folds across ten tasks. Tree prefixes "
          "indicate resampling after each bootstrap. Unprefixed sampler names "
          "indicate resampling before the forest. Original is a standard random forest. FixedSubset is a post hoc per-tree control with shared columns.\n")
    print("## Equal-weight task means\n")
    metrics = ["ap", "auc", "disagree", "minority_disagree", "error_corr",
               "tree_error", "minority_error", "both_miss"]
    table(scores.groupby("method")[metrics].mean().loc[ORDER].map("{:.4f}".format))
    print(f"Error correlations used {int(df.valid_pairs.sum()):,} of "
          f"{780 * len(df):,} possible tree pairs across folds.\n")
    print("## Paired differences in average precision\n")
    print("Differences are left minus right. W/T/L counts tasks. Intervals are "
          "descriptive, unadjusted 95% bootstrap intervals across tasks.\n")
    draws = np.random.default_rng(42).integers(10, size=(20000, 10))
    pairs = list(zip(TREE, ONCE)) + [("TreeSubset", m) for m in BASE + TREE + ["FixedSubset"] if m != "TreeSubset"]
    rows = {}
    for left, right in pairs:
        d = scores.xs(left, level="method") - scores.xs(right, level="method")
        lo, hi = np.quantile(d.ap.to_numpy()[draws].mean(axis=1), [.025, .975])
        rows[f"{left} − {right}"] = [
            f"{d.ap.mean():+.4f}", f"[{lo:+.4f}, {hi:+.4f}]",
            f"{sum(d.ap > 0)}/{sum(d.ap == 0)}/{sum(d.ap < 0)}",
            f"{d.disagree.mean():+.4f}", f"{d.error_corr.mean():+.4f}"]
    out = pd.DataFrame.from_dict(rows, orient="index", columns=[
        "Δ AP", "AP interval", "W/T/L", "Δ disagreement", "Δ error correlation"])
    out.index.name = "Comparison"
    table(out)
    print("## Diversity and tree strength for per-tree SubsetSMOTE\n")
    print("Each entry is TreeSubset minus the comparator with its paired 95% interval.\n")
    rows = {}
    for method in ["Subset", "FixedSubset", "Original"]:
        d = scores.xs("TreeSubset", level="method") - scores.xs(method, level="method")
        entries = []
        for metric in metrics[2:]:
            lo, hi = np.quantile(d[metric].to_numpy()[draws].mean(axis=1), [.025, .975])
            entries.append(f"{d[metric].mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
        rows[method] = entries
    comparisons = pd.DataFrame(rows, index=metrics[2:])
    comparisons.index.name = "Metric"
    table(comparisons)
    for metric in ["ap", "auc", "disagree", "minority_disagree", "error_corr", "both_miss"]:
        print(f"## {metric} by dataset\n")
        table(scores[metric].unstack()[ORDER].map("{:.4f}".format))


if __name__ == "__main__":
    report()
