"""Wyscout-base xG: the first model on the commercial route (no StatsBomb data in training).

Trained only on Wyscout public data (CC BY 4.0, data/wyscout/shots.parquet from
wyscout_extract.py), with features every provider records: shot location
(geometry) plus the portable context in features.portable_context. No player
positions: Wyscout has no freeze frames.

Clean-room rules (docs/own-data-strategy.md):
  * training, early stopping and the choice between variants use Wyscout only
    (match-level 70/15/15 split of Wyscout, seed 42);
  * Wyscout matches that are also in StatsBomb open data (WC 2018, Barcelona's
    2017/18 La Liga) are left out of training;
  * StatsBomb data is used only to score the finished models, on the fixed
    StatsBomb test set, next to every earlier model.

Models (all trained on Wyscout train, early-stopped on Wyscout val):
  wy_dist_angle  logistic on distance + angle
  wy_gbm_loc     LightGBM: geometry + head/foot + direct free kick
  wy_gbm_ctx     LightGBM: wy_gbm_loc + counter, cross, corner, through ball
The primary model is the one with the lower Wyscout val log loss (decided
before looking at StatsBomb).

References on the StatsBomb test set (research only, trained on StatsBomb):
  sb_dist_angle, sb_gbm_no_frame (v1 without positions), sb_gbm_same_features
  (StatsBomb-trained with exactly the Wyscout-base features: separates
  "different data" from "fewer features"), v1, v2 pure/hybrid, blend, and
  StatsBomb's own xG.

Writes reports/wyscout_base_metrics.json, reports/wyscout_base_calibration.png,
models/xg_wyscout_base.txt (+ .json with features and provenance).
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
from scipy.optimize import minimize_scalar
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: so this file also runs on its own
from model.baseline import scores
from model.eval_v2 import bootstrap
from model.features import (PORTABLE_CTX, PORTABLE_LOC, context, freeze_frame_features, geometry,
                      portable_context)
from model.train_v1 import PARAMS, logit

ROOT = Path(__file__).resolve().parents[2]
DATA, REPORTS, MODELS = ROOT / "data", ROOT / "reports", ROOT / "models"
DIST_ANGLE = ["distance", "angle", "log_distance"]
SEED = 42


def split_matches(df):
    """Match-level 70/15/15 split stratified by competition (same recipe as split.py)."""
    rng = np.random.default_rng(SEED)
    assign = {}
    for _, g in df.groupby("competition"):
        ids = np.sort(g.match_id.unique())
        rng.shuffle(ids)
        n = len(ids)
        n_test, n_val = round(0.15 * n), round(0.15 * n)
        for i, m in enumerate(ids):
            assign[m] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return df.match_id.map(assign).values


def fit_gbm(X, y, tr, va):
    dtr = lgb.Dataset(X[tr], y[tr])
    dva = lgb.Dataset(X[va], y[va], reference=dtr)
    return lgb.train(PARAMS, dtr, num_boost_round=5000, valid_sets=[dva],
                     callbacks=[lgb.early_stopping(200, verbose=False)])


def features(df, cols):
    return pd.concat([geometry(df), portable_context(df, cols)], axis=1)


def table(res):
    return pd.DataFrame(res).T[["log_loss", "brier", "auc", "mean_pred", "n"]].round(4).to_string()


def main():
    REPORTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    # ---------- Wyscout: train, choose, score in-domain ----------
    wy = pd.read_parquet(DATA / "wyscout" / "shots.parquet")
    wy = wy[(wy.shot_type != "Penalty") & ~wy.overlaps_statsbomb].reset_index(drop=True)
    wsplit = split_matches(wy)
    wyy = wy.is_goal.values
    wtr, wva, wte = wsplit == "train", wsplit == "val", wsplit == "test"
    print("Wyscout (no overlap, no penalties):",
          {s: int((wsplit == s).sum()) for s in ["train", "val", "test"]}, "goal rate", round(wyy.mean(), 4))

    variants = {"wy_gbm_loc": PORTABLE_LOC, "wy_gbm_ctx": PORTABLE_CTX}
    models, wy_preds = {}, {}
    geo_w = geometry(wy)
    da = LogisticRegression(C=1e6, max_iter=1000).fit(geo_w.loc[wtr, DIST_ANGLE], wyy[wtr])
    wy_preds["wy_dist_angle"] = da.predict_proba(geo_w[DIST_ANGLE])[:, 1]
    for name, cols in variants.items():
        X = features(wy, cols)
        models[name] = fit_gbm(X, wyy, wtr, wva)
        wy_preds[name] = models[name].predict(X, num_iteration=models[name].best_iteration)
    results = {"wyscout_n": {s: int((wsplit == s).sum()) for s in ["train", "val", "test"]},
               "n_trees": {k: m.best_iteration for k, m in models.items()}}
    for s, idx in [("val", wva), ("test", wte)]:
        results[f"wyscout_{s}"] = {k: scores(wyy[idx], v[idx]) for k, v in wy_preds.items()}
        print(f"\nWyscout {s}:\n{table(results[f'wyscout_{s}'])}")
    primary = min(variants, key=lambda k: results["wyscout_val"][k]["log_loss"])
    results["primary"] = primary
    print(f"\nprimary (lowest Wyscout val log loss): {primary}")

    # ---------- StatsBomb test set: every model side by side ----------
    shots = pd.read_parquet(DATA / "shots.parquet")
    ff = pd.read_parquet(DATA / "freeze_frames.parquet")
    df = shots[shots.shot_type != "Penalty"].reset_index(drop=True)
    y, split, match = df.is_goal.values, df.split.values, df.match_id.values
    sb = df.statsbomb_xg.values
    tr, va, te = split == "train", split == "val", split == "test"

    preds = {}
    for name, cols in variants.items():
        m = models[name]
        preds[name] = m.predict(features(df, cols), num_iteration=m.best_iteration)
    preds["wy_dist_angle"] = da.predict_proba(geometry(df)[DIST_ANGLE])[:, 1]

    # StatsBomb-trained references (research only)
    geo = geometry(df)
    sda = LogisticRegression(C=1e6, max_iter=1000).fit(geo.loc[tr, DIST_ANGLE], y[tr])
    preds["sb_dist_angle"] = sda.predict_proba(geo[DIST_ANGLE])[:, 1]
    X_nf = pd.concat([geo, context(df)], axis=1)
    m_nf = fit_gbm(X_nf, y, tr, va)
    preds["sb_gbm_no_frame"] = m_nf.predict(X_nf, num_iteration=m_nf.best_iteration)
    X_same = features(df, variants[primary])
    m_same = fit_gbm(X_same, y, tr, va)
    preds["sb_gbm_same_features"] = m_same.predict(X_same, num_iteration=m_same.best_iteration)
    v1 = lgb.Booster(model_file=str(MODELS / "xg_v1.txt"))
    X1 = pd.concat([geo, context(df), freeze_frame_features(df, ff)], axis=1)[v1.feature_name()]
    preds["v1_lightgbm"] = v1.predict(X1)
    z = np.load(DATA / "v2_dataset.npz")
    assert (df.shot_id.values == z["shot_id"]).all(), "row order mismatch with v2 data"
    for v in ["pure", "hybrid"]:
        preds[f"v2_{v}"] = np.load(DATA / f"v2_preds_{v}.npy")
    preds["blend_v1_v2hybrid"] = 1 / (1 + np.exp(-(logit(preds["v1_lightgbm"]) + logit(preds["v2_hybrid"])) / 2))

    has_sb = ~np.isnan(sb)
    for label, idx in [("statsbomb_test", te), ("statsbomb_test_male", te & (df.gender == "male").values)]:
        res = {k: scores(y[idx], v[idx]) for k, v in preds.items()}
        res["statsbomb_xg"] = scores(y[idx & has_sb], sb[idx & has_sb])
        res = dict(sorted(res.items(), key=lambda kv: kv[1]["log_loss"]))
        results[label] = res
        print(f"\n{label}:\n{table(res)}")

    # paired comparisons: positive = Wyscout-base better, 95% match-bootstrap CI
    cmp_idx = te & has_sb
    pw = preds[primary][cmp_idx]
    results["bootstrap_test"] = {}
    print(f"\n{primary} vs each model on StatsBomb test (log-loss gain, + = {primary} better):")
    for ref in ["statsbomb_xg", "blend_v1_v2hybrid", "v1_lightgbm", "v2_pure", "sb_gbm_no_frame",
                "sb_gbm_same_features", "sb_dist_angle", "wy_dist_angle"]:
        pr = sb[cmp_idx] if ref == "statsbomb_xg" else preds[ref][cmp_idx]
        g, lo, hi = bootstrap(y[cmp_idx], pr, pw, match[cmp_idx])
        sig = "significant" if lo > 0 or hi < 0 else "not significant"
        results["bootstrap_test"][f"{primary}_vs_{ref}"] = [g, lo, hi]
        print(f"  vs {ref:<22} {g:+.4f}  [{lo:+.4f}, {hi:+.4f}]  {sig}")

    # Diagnostic only (paper, not the product model): how much of the provider gap is a
    # level / scale miscalibration? Refit intercept (and slope) of the primary model on
    # StatsBomb val, score on test. The product model is recalibrated on own data instead.
    zv, zt = logit(preds[primary][va]), logit(preds[primary][te])
    yv = y[va]

    def nll(c):                                  # log loss on val after adding c to the logit
        return np.mean(yv * np.logaddexp(0, -(zv + c)) + (1 - yv) * np.logaddexp(0, zv + c))

    c = minimize_scalar(nll, bounds=(-2, 2), method="bounded").x
    platt = LogisticRegression(C=1e6, max_iter=1000).fit(zv[:, None], yv)
    diag = {"intercept": {"shift_logit": float(c), **scores(y[te], 1 / (1 + np.exp(-(zt + c))))},
            "platt": {"slope": float(platt.coef_[0, 0]), "intercept": float(platt.intercept_[0]),
                      **scores(y[te], platt.predict_proba(zt[:, None])[:, 1])}}
    results["diagnostic_recalibrated_on_statsbomb_val"] = diag
    print("\ndiagnostic (recalibrated on StatsBomb val, scored on test; NOT a product model):")
    print(pd.DataFrame(diag).T.round(4).to_string())
    results["statsbomb_test_goal_rate"] = float(y[te].mean())

    # calibration on StatsBomb test
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    for name, p, mask in [(f"Wyscout-base ({primary})", preds[primary], te),
                          ("StatsBomb-trained, same features", preds["sb_gbm_same_features"], te),
                          ("blend v1+v2 (StatsBomb)", preds["blend_v1_v2hybrid"], te),
                          ("StatsBomb xG", sb, te & has_sb)]:
        frac, mean = calibration_curve(y[mask], p[mask], n_bins=15, strategy="quantile")
        ax.plot(mean, frac, marker="o", ms=4, label=name)
    ax.set(xlabel="predicted P(goal)", ylabel="observed goal rate", xlim=(0, 1), ylim=(0, 1),
           title="Calibration on the StatsBomb test set")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(REPORTS / "wyscout_base_calibration.png", dpi=130)

    m = models[primary]
    m.save_model(str(MODELS / "xg_wyscout_base.txt"), num_iteration=m.best_iteration)
    (MODELS / "xg_wyscout_base.json").write_text(json.dumps({
        "model": primary, "features": m.feature_name(),
        "trained_on": "Wyscout public data 2017/18 + Euro 2016, minus WC 2018 and Barcelona La Liga 2017/18",
        "licence": "CC BY 4.0 (Pappalardo et al. 2019, Scientific Data 6:236; figshare 10.6084/m9.figshare.c.4415000.v5)",
        "statsbomb_data_used_for_training": False,
    }, indent=2))
    (REPORTS / "wyscout_base_metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
