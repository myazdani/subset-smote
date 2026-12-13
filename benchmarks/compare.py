"""Compare new scores with the frozen baseline file."""
import pandas as pd

from .summarize import ROOT, METHODS, summarize, table


def compare():
    frozen = pd.read_csv(ROOT / "folds.csv")
    new = pd.read_csv(ROOT / "discriminative.csv")
    keys = ["dataset", "n", "p", "positives", "model", "repeat", "fold", "test_pos"]
    expected = frozen[frozen.method == "SMOTE"][keys].reset_index(drop=True)
    pd.testing.assert_frame_equal(expected, new[keys])
    combined = pd.concat([frozen, new])
    summarize(combined, METHODS + ["Discriminative"])
    print("## Post hoc sensitivity to individual datasets\n")
    print("Mean paired AP difference from SMOTE after omitting each task. "
          "Positive values favor Discriminative.\n")
    means = combined.groupby(["dataset", "model", "method"]).ap.mean().unstack()
    delta = (means.Discriminative - means.SMOTE).unstack()
    leave_one_out = (delta.sum() - delta) / (len(delta) - 1)
    leave_one_out.index.name = "Omitted task"
    table(leave_one_out.map("{:+.5f}".format))
    print("## Discriminative samples identical to their anchors\n")
    movement = pd.read_csv(ROOT / "movement.csv")
    ids = ["dataset", "repeat", "fold"]
    pd.testing.assert_frame_equal(new.loc[new.model == "LR", ids].reset_index(drop=True),
                                  movement[ids])
    counts = movement.groupby("dataset")[["generated", "unchanged"]].sum()
    counts.loc["Total"] = counts.sum()
    counts["unchanged fraction"] = (counts.unchanged / counts.generated).map("{:.2%}".format)
    table(counts)


if __name__ == "__main__":
    compare()
