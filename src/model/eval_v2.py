"""Compare v2 (set transformer) with v1 (LightGBM) and StatsBomb xG.

Rows are the non-penalty shots in data/v2_dataset.npz (same order as v1's
training frame). Reports val and test metrics, match-bootstrap CIs for the
test log-loss differences, and a calibration plot.
"""
import sys
import json
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: so this file also runs on its own
from model.baseline import scores
from model.features import context, freeze_frame_features, geometry

ROOT = Path(__file__).resolve().parents[2]
DATA, REPORTS = ROOT / "data", ROOT / "reports"


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def bootstrap(y, a, b, match, n=2000, seed=0):
    """Mean log-loss gain of b over a, with 95% CI resampling whole matches."""
    a, b = np.clip(a, 1e-6, 1 - 1e-6), np.clip(b, 1e-6, 1 - 1e-6)
    d = (-(y * np.log(a) + (1 - y) * np.log(1 - a))) - (-(y * np.log(b) + (1 - y) * np.log(1 - b)))
    _, g = np.unique(match, return_inverse=True)
    sums, cnt = np.bincount(g, d), np.bincount(g)
    rng = np.random.default_rng(seed)
    bs = [sums[ix].sum() / cnt[ix].sum() for ix in (rng.integers(0, len(sums), len(sums)) for _ in range(n))]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    z = np.load(DATA / "v2_dataset.npz")
    y, split, match, sb = z["y"], z["split"], z["match_id"], z["statsbomb_xg"]

    shots = pd.read_parquet(DATA / "shots.parquet")
    ff = pd.read_parquet(DATA / "freeze_frames.parquet")
    df = shots[shots.shot_type != "Penalty"].reset_index(drop=True)
    assert (df.shot_id.values == z["shot_id"]).all(), "row order mismatch between v1 and v2 data"
    m = lgb.Booster(model_file=str(ROOT / "models" / "xg_v1.txt"))
    X = pd.concat([geometry(df), context(df), freeze_frame_features(df, ff)], axis=1)[m.feature_name()]

    preds = {"v1_lightgbm": m.predict(X)}
    for v in ["pure", "hybrid"]:
        f = DATA / f"v2_preds_{v}.npy"
        if f.exists():
            preds[f"v2_{v}"] = np.load(f)
    if "v2_hybrid" in preds:
        preds["blend_v1_v2hybrid"] = 1 / (1 + np.exp(-(logit(preds["v1_lightgbm"]) + logit(preds["v2_hybrid"])) / 2))

    results = {}
    for s in ["val", "test"]:
        idx = split == s
        has_sb = idx & ~np.isnan(sb)
        res = {k: scores(y[idx], v[idx]) for k, v in preds.items()}
        res["statsbomb_xg"] = scores(y[has_sb], sb[has_sb])
        results[s] = res
        print(f"\n{s}:")
        print(pd.DataFrame(res).T[["log_loss", "brier", "auc", "mean_pred"]].round(4).to_string())

    te = (split == "test") & ~np.isnan(sb)
    print("\ntest log-loss gain (positive = second model better), 95% match-bootstrap CI:")
    results["bootstrap_test"] = {}
    pairs = [("v1_lightgbm", k) for k in preds if k != "v1_lightgbm"] + \
            [("statsbomb_xg", k) for k in preds]
    for a, b in pairs:
        pa = sb[te] if a == "statsbomb_xg" else preds[a][te]
        g, lo, hi = bootstrap(y[te], pa, preds[b][te], match[te])
        results["bootstrap_test"][f"{b}_vs_{a}"] = [g, lo, hi]
        print(f"  {b:>20} vs {a:<14} {g:+.4f}  [{lo:+.4f}, {hi:+.4f}]")

    test = split == "test"
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    for k in [k for k in ["v1_lightgbm", "v2_pure", "v2_hybrid"] if k in preds]:
        frac, mean = calibration_curve(y[test], preds[k][test], n_bins=15, strategy="quantile")
        ax.plot(mean, frac, marker="o", ms=4, label=k)
    ax.set(xlabel="predicted P(goal)", ylabel="observed goal rate", xlim=(0, 1), ylim=(0, 1),
           title="Calibration on test set (non-penalty shots)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "v2_calibration.png", dpi=130)
    (REPORTS / "v2_metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
