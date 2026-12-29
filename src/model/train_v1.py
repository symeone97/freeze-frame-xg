"""v1 xG: LightGBM on geometry + freeze-frame physics features + context.

No penalties and no direct corners (features.modelled). Trains on train, early-stops on val, reports on val and
test. Three ablations to see where the gain comes from:
  physics_only   logistic recalibration of physics_xg alone (no learning beyond 2 params)
  gbm_no_frame   LightGBM on geometry + context (no player positions)
  gbm_full       LightGBM on geometry + context + freeze-frame features  <- v1
References: constant, baseline (distance+angle logistic), StatsBomb xG.

Writes reports/v1_metrics.json, reports/v1_calibration.png,
reports/v1_importance.csv, models/xg_v1.txt.
With a physics_params.json argument (from fit_physics.py) the same files are
written with a v1b tag instead.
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
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: so this file also runs on its own
from model.baseline import scores
from model.features import context, freeze_frame_features, geometry, modelled

ROOT = Path(__file__).resolve().parents[2]
DATA, REPORTS, MODELS = ROOT / "data", ROOT / "reports", ROOT / "models"
PARAMS = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=100,
              feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
              cat_smooth=20, verbose=-1, seed=42,
              deterministic=True, force_row_wise=True)   # identical model on every run


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_gbm(X, y, split):
    tr, va = split == "train", split == "val"
    dtr = lgb.Dataset(X[tr], y[tr])
    dva = lgb.Dataset(X[va], y[va], reference=dtr)
    return lgb.train(PARAMS, dtr, num_boost_round=5000, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(200, verbose=False)])


def main(phys_file=None):
    """phys_file: optional JSON from fit_physics.py; outputs are then tagged v1b."""
    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)
    phys = json.loads(Path(phys_file).read_text())["params"] if phys_file else None
    tag = "v1b" if phys else "v1"
    shots = pd.read_parquet(DATA / "shots.parquet")
    ff = pd.read_parquet(DATA / "freeze_frames.parquet")
    df = shots[modelled(shots)].reset_index(drop=True)
    geo, ctx, frm = geometry(df), context(df), freeze_frame_features(df, ff, phys=phys)
    y, split = df.is_goal.values, df.split.values
    tr = split == "train"

    X_noframe = pd.concat([geo, ctx], axis=1)
    X_full = pd.concat([geo, ctx, frm], axis=1)

    preds = {}
    # references
    base_rate = y[tr].mean()
    preds["constant"] = np.full(len(df), base_rate)
    bl = LogisticRegression(C=1e6, max_iter=1000).fit(geo.loc[tr, ["distance", "angle", "log_distance"]], y[tr])
    preds["baseline_dist_angle"] = bl.predict_proba(geo[["distance", "angle", "log_distance"]])[:, 1]
    # physics prior alone, recalibrated (missing frame -> base rate)
    z = logit(frm.physics_xg.fillna(base_rate)).values.reshape(-1, 1)
    ph = LogisticRegression(C=1e6).fit(z[tr], y[tr])
    preds["physics_only"] = ph.predict_proba(z)[:, 1]
    # gradient boosting
    m_nf = fit_gbm(X_noframe, y, split)
    preds["gbm_no_frame"] = m_nf.predict(X_noframe, num_iteration=m_nf.best_iteration)
    m = fit_gbm(X_full, y, split)
    preds["gbm_full"] = m.predict(X_full, num_iteration=m.best_iteration)
    print(f"trees: no_frame={m_nf.best_iteration}, full={m.best_iteration}")

    results = {"n_trees": {"gbm_no_frame": m_nf.best_iteration, "gbm_full": m.best_iteration}}
    for s in ["val", "test"]:
        idx = split == s
        res = {k: scores(y[idx], v[idx]) for k, v in preds.items()}
        sb = idx & df.statsbomb_xg.notna().values
        res["statsbomb_xg"] = scores(y[sb], df.statsbomb_xg.values[sb])
        results[s] = res
        print(f"\n{s}:")
        print(pd.DataFrame(res).T[["log_loss", "brier", "auc", "mean_pred", "n"]].round(4).to_string())

    # calibration plot on test
    te = split == "test"
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    for name, p in [("baseline (distance+angle)", preds["baseline_dist_angle"][te]),
                    (f"{tag} LightGBM", preds["gbm_full"][te]),
                    ("StatsBomb xG", df.statsbomb_xg.fillna(base_rate).values[te])]:
        frac, mean = calibration_curve(y[te], p, n_bins=15, strategy="quantile")
        ax.plot(mean, frac, marker="o", ms=4, label=name)
    ax.set(xlabel="predicted P(goal)", ylabel="observed goal rate", xlim=(0, 1), ylim=(0, 1),
           title="Calibration on test set (non-penalty shots)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / f"{tag}_calibration.png", dpi=130)

    imp = pd.DataFrame({"feature": X_full.columns,
                        "gain": m.feature_importance("gain")}).sort_values("gain", ascending=False)
    imp["gain_share"] = (imp.gain / imp.gain.sum()).round(4)
    imp.to_csv(REPORTS / f"{tag}_importance.csv", index=False)
    print("\ntop features (share of gain):")
    print(imp.head(15)[["feature", "gain_share"]].to_string(index=False))

    m.save_model(str(MODELS / f"xg_{tag}.txt"), num_iteration=m.best_iteration)
    (REPORTS / f"{tag}_metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)
