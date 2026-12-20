"""Retrain v1 with every World Cup 2022 match left out, so PFF's WC2022 shots are a clean test.

Same features and LightGBM settings as train_v1.py (default physics constants).
Writes models/xg_v1_noWC22.txt.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: so this file also runs on its own
from model.features import context, freeze_frame_features, geometry
from model.train_v1 import fit_gbm

ROOT = Path(__file__).resolve().parents[2]
DATA, MODELS = ROOT / "data", ROOT / "models"


def is_wc22(df):
    return (df.competition == "FIFA World Cup") & (df.season == "2022")


def main():
    shots = pd.read_parquet(DATA / "shots.parquet")
    ff = pd.read_parquet(DATA / "freeze_frames.parquet")
    df = shots[(shots.shot_type != "Penalty") & ~is_wc22(shots)].reset_index(drop=True)
    X = pd.concat([geometry(df), context(df), freeze_frame_features(df, ff)], axis=1)
    m = fit_gbm(X, df.is_goal.values, df.split.values)
    m.save_model(str(MODELS / "xg_v1_noWC22.txt"), num_iteration=m.best_iteration)
    print(f"trained on {(df.split == 'train').sum()} shots, early-stopped on {(df.split == 'val').sum()}, "
          f"{m.best_iteration} trees, WC2022 excluded: {is_wc22(shots).sum()} shots")


if __name__ == "__main__":
    main()
