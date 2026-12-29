"""Build the v2 dataset: every shot as a set of player tokens plus a global vector.

Output: data/v2_dataset.npz with
  pos     (N, 23, 2) float32  metres, goal-centred: X = distance in front of the
                               goal line, Y = sideways offset from the goal centre.
                               Token 0 is always the shooter.
  role    (N, 23)    int8     0 shooter, 1 teammate, 2 opponent, 3 opponent keeper,
                               4 teammate keeper, -1 padding
  geo     (N, G)     float32  standardised geometry features (pure + hybrid)
  phys    (N, P)     float32  standardised v1 freeze-frame physics features (hybrid only)
  ctx     (N, C)     float32  one-hot context + booleans
  y, split, shot_id, match_id, statsbomb_xg
and a small JSON sidecar with column names, the flip-swap indices and the
standardisation constants (so the app can rebuild inputs for one shot).

No penalties and no direct corners (features.modelled), matching v1.
"""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: so this file also runs on its own
from model.features import BOOLEAN, CATEGORICAL, YD, freeze_frame_features, geometry, modelled

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
MAX_TOKENS = 23
GOAL_X, GOAL_Y = 120 * YD, 40 * YD


def roles_of(teammate, keeper):
    return np.where(teammate, np.where(keeper, 4, 1), np.where(keeper, 3, 2))


def build_tokens(shots: pd.DataFrame, ff: pd.DataFrame):
    n = len(shots)
    pos = np.zeros((n, MAX_TOKENS, 2), np.float32)
    role = np.full((n, MAX_TOKENS), -1, np.int8)
    pos[:, 0, 0] = GOAL_X - shots.x.values * YD
    pos[:, 0, 1] = shots.y.values * YD - GOAL_Y
    role[:, 0] = 0
    idx = pd.Series(np.arange(n), index=shots.shot_id.values)
    f = ff[ff.shot_id.isin(idx.index)].copy()
    f["row"] = idx.loc[f.shot_id].values
    f["slot"] = f.groupby("row").cumcount() + 1
    f = f[f.slot < MAX_TOKENS]
    r, s = f.row.values, f.slot.values
    pos[r, s, 0] = GOAL_X - f.x.values * YD
    pos[r, s, 1] = f.y.values * YD - GOAL_Y
    role[r, s] = roles_of(f.teammate.values, f.is_keeper.values)
    return pos, role


def context_onehot(df: pd.DataFrame, columns=None):
    oh = pd.get_dummies(df[CATEGORICAL].astype(object).fillna("NA"), prefix=CATEGORICAL, prefix_sep="=")
    oh = pd.concat([oh, df[BOOLEAN].astype(int)], axis=1).astype(np.float32)
    if columns is not None:
        oh = oh.reindex(columns=columns, fill_value=0.0)
    return oh


def standardise(frame: pd.DataFrame, stats=None):
    """NaN -> train mean after scaling (i.e. 0), plus a missing-indicator column when any NaN exists."""
    if stats is None:
        stats = {c: (float(frame[c].mean()), float(frame[c].std() or 1.0)) for c in frame.columns}
    out = pd.DataFrame({c: (frame[c] - m) / s for c, (m, s) in stats.items()}, index=frame.index)
    out["frame_missing"] = frame.isna().any(axis=1).astype(float)
    return out.fillna(0.0).astype(np.float32), stats


def main():
    shots = pd.read_parquet(DATA / "shots.parquet")
    ff = pd.read_parquet(DATA / "freeze_frames.parquet")
    df = shots[modelled(shots)].reset_index(drop=True)
    tr = (df.split == "train").values

    pos, role = build_tokens(df, ff)
    geo_raw = geometry(df)
    phys_raw = freeze_frame_features(df, ff)
    _, geo_stats = standardise(geo_raw[tr])
    _, phys_stats = standardise(phys_raw[tr])
    geo, _ = standardise(geo_raw, geo_stats)
    phys, _ = standardise(phys_raw, phys_stats)
    ctx = context_onehot(df)
    ctx_cols = ctx.columns.tolist()
    left, right = ctx_cols.index("body_part=Left Foot"), ctx_cols.index("body_part=Right Foot")

    np.savez_compressed(
        DATA / "v2_dataset.npz", pos=pos, role=role, geo=geo.values, phys=phys.values, ctx=ctx.values,
        y=df.is_goal.values.astype(np.float32), split=np.asarray(df.split.tolist(), dtype="U5"),
        shot_id=np.asarray(df.shot_id.tolist(), dtype="U36"), match_id=df.match_id.values.astype(np.int64),
        statsbomb_xg=df.statsbomb_xg.values.astype(np.float32))
    meta = {"geo_cols": geo.columns.tolist(), "phys_cols": phys.columns.tolist(), "ctx_cols": ctx_cols,
            "flip_swap": [left, right], "geo_stats": geo_stats, "phys_stats": phys_stats,
            "max_tokens": MAX_TOKENS}
    (DATA / "v2_meta.json").write_text(json.dumps(meta, indent=1))
    n_tok = (role >= 0).sum(1)
    print(f"{len(df)} shots | tokens per shot: median {np.median(n_tok):.0f}, max {n_tok.max()} | "
          f"geo {geo.shape[1]}, phys {phys.shape[1]}, ctx {ctx.shape[1]} | "
          f"roles: {np.bincount(role[role >= 0])}")


if __name__ == "__main__":
    main()
