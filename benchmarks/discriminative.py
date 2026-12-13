"""Replay SMOTE to verify fold alignment and score the new rule."""
import pandas as pd
from threadpoolctl import threadpool_limits
from imblearn.over_sampling import SMOTE

from bass import DiscriminativeSubsetSMOTE
from .run import ROOT, evaluate, tasks


def run():
    frozen = pd.read_csv(ROOT / "folds.csv")
    diagnostics, scores = [], []
    methods = [("Discriminative", DiscriminativeSubsetSMOTE), ("SMOTE", SMOTE)]
    with threadpool_limits(limits=1):
        for name, X, y in tasks():
            print(name, flush=True)
            df = pd.DataFrame(evaluate(name, X, y, methods, diagnostics))
            replay = df[df.method == "SMOTE"].reset_index(drop=True)
            expected = frozen[(frozen.dataset == name) & (frozen.method == "SMOTE")]
            pd.testing.assert_frame_equal(replay, expected.reset_index(drop=True),
                                          atol=1e-12, rtol=0)
            scores.append(df[df.method == "Discriminative"])
    pd.concat(scores).to_csv(ROOT / "discriminative.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(ROOT / "movement.csv", index=False)


if __name__ == "__main__":
    run()
