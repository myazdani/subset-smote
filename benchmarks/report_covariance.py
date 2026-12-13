"""Check alignment and report the ten-method benchmark."""
import numpy as np
import pandas as pd

from .summarize import METHODS, ROOT, summarize, table


def report():
    methods = METHODS + ["Discriminative", "RandomOver", "Weighted", "Shuffled", "Covariance"]
    data = pd.concat([pd.read_csv(ROOT / f"{file}.csv")
                      for file in ("folds", "discriminative", "covariance")])
    keys = ["dataset", "repeat", "fold"]
    assert data.groupby(keys + ["model", "n", "p", "positives", "test_pos"]).size().eq(10).all()
    summarize(data, methods)

    groups = pd.read_csv(ROOT / "groups.csv")
    real = groups[groups.method == "Covariance"].set_index(keys)
    shuffled = groups[groups.method == "Shuffled"].set_index(keys)
    matched = ["selected", "generated", "grouped", "p"]
    pd.testing.assert_frame_equal(real[matched], shuffled[matched])
    assert len(real) == 150 and real.index.is_unique
    paired = data.pivot(index=keys + ["model"], columns="method", values="ap")
    inactive = real[real.grouped == 0].index
    same = paired[paired.index.droplevel("model").isin(inactive)]
    np.testing.assert_array_equal(same.Covariance, same.Shuffled)
    print("## Group sizes and exact anchor copies\n")
    print("Active folds have at least one multi-feature group. Width counts "
          "selected columns per generated row. Copy rates compare rows with their anchors.\n")
    stats = real.assign(active=real.grouped > 0, budget=np.floor(np.sqrt(real.p)),
                        width=real.selected / real.generated, shuffled=shuffled.unchanged)
    summary = stats.groupby("dataset").agg(
        active=("active", "sum"), budget=("budget", "first"), width=("width", "mean"),
        generated=("generated", "sum"), copies=("unchanged", "sum"), shuffled=("shuffled", "sum"))
    summary["width"] = summary.width.map("{:.2f}".format)
    for col in ("copies", "shuffled"):
        summary[col] = (summary[col] / summary.generated).map("{:.2%}".format)
    table(summary)

    print("## Relative covariance error of generated rows\n")
    print("Lower is closer to the training minority covariance. "
          "This diagnostic measures second moments only.\n")
    geometry = pd.read_csv(ROOT / "geometry.csv")
    check = geometry.merge(groups, on=keys + ["method"], validate="one_to_one")
    assert len(check) == 300
    np.testing.assert_allclose(check.drift_x, check.drift_y, atol=1e-12, rtol=0)
    drift = geometry.pivot(index=keys, columns="method", values="drift")
    assert drift.shape == (150, 8) and np.isfinite(drift.values).all()
    means = drift.groupby("dataset").mean()
    means.loc["Mean"] = means.mean()
    table(means.map("{:.4f}".format))


if __name__ == "__main__":
    report()
