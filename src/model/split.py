"""Match-level train/val/test split (70/15/15), stratified by competition.

Shots from one match never appear in two splits, so the model can't learn
match-specific quirks and get scored on them. Adds a `split` column to
data/shots.parquet.
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data"
SEED = 42


def main():
    shots = pd.read_parquet(DATA / "shots.parquet")
    rng = np.random.default_rng(SEED)
    assign = {}
    for _, g in shots.groupby("competition"):
        ids = g.match_id.unique()
        rng.shuffle(ids)
        n = len(ids)
        n_test, n_val = round(0.15 * n), round(0.15 * n)
        for i, m in enumerate(ids):
            assign[m] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    shots["split"] = shots.match_id.map(assign)
    shots.to_parquet(DATA / "shots.parquet", index=False)
    print(shots.groupby("split").agg(matches=("match_id", "nunique"),
                                     shots=("shot_id", "size"),
                                     goal_rate=("is_goal", "mean")))


if __name__ == "__main__":
    main()
