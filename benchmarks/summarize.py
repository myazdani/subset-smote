"""Generate the result tables from the paired validation scores."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
METHODS = ["Original", "SMOTE", "Subset", "LocalRandom", "Adaptive"]


def table(frame):
    print("| " + " | ".join([frame.index.name, *frame.columns]) + " |")
    print("|---" + "|---:" * len(frame.columns) + "|")
    for name, row in frame.iterrows():
        print(f"| {name} | " + " | ".join(map(str, row)) + " |")
    print()


def summarize(df, methods=METHODS):
    candidate = methods[-1]
    key = ["dataset", "model", "repeat", "fold"]
    assert len(df) == 10 * 2 * 3 * 5 * len(methods)
    assert not df.duplicated(key + ["method"]).any()
    assert df.groupby(key).test_pos.nunique().eq(1).all()
    assert df.groupby(["dataset", "model", "method"]).size().eq(15).all()
    assert df[["ap", "auc"]].apply(lambda x: x.between(-1e-12, 1 + 1e-12)).all().all()
    print("# Cross-validation results\n")
    print("Each dataset has equal weight. AP is minority-class average precision. "
          "Each score averages 15 folds per task. See [protocol](README.md).\n")
    sizes = df.groupby("dataset")[["n", "p", "positives"]].first()
    sizes["prevalence"] = (sizes.positives / sizes.n).map("{:.1%}".format)
    table(sizes)
    for model, title in [("RF", "Random forest"), ("LR", "Logistic regression")]:
        print(f"## {title}\n")
        rows = df[df.model == model]
        paired = rows.pivot(index=["dataset", "repeat", "fold"], columns="method",
                            values="ap")[methods]
        assert paired.shape == (150, len(methods)) and paired.notna().all().all()
        scores = paired.groupby("dataset").mean()
        print("### Average precision\n")
        display = scores.copy()
        display.loc["Mean"] = scores.mean()
        table(display.map("{:.4f}".format))
        print(f"### {candidate} minus each comparator in average precision\n")
        rng = np.random.default_rng(42)
        indices = rng.integers(0, len(scores), size=(20000, len(scores)))
        summary = {}
        for method in methods[:-1]:
            delta = (scores[candidate] - scores[method]).to_numpy()
            lo, hi = np.quantile(delta[indices].mean(axis=1), [.025, .975])
            summary[method] = [f"{delta.mean():+.4f}", f"[{lo:+.4f}, {hi:+.4f}]",
                               f"{sum(delta > 0)}/{sum(delta == 0)}/{sum(delta < 0)}"]
        frame = pd.DataFrame.from_dict(summary, orient="index",
                                       columns=["Mean difference", "95% interval", "W/T/L"])
        frame.index.name = "Comparator"
        table(frame)
        print("### ROC AUC\n")
        auc = rows.groupby(["dataset", "method"]).auc.mean().unstack()[methods]
        auc.loc["Mean"] = auc.mean()
        table(auc.map("{:.4f}".format))


if __name__ == "__main__":
    summarize(pd.read_csv(ROOT / "folds.csv", keep_default_na=False))
