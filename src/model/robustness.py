"""Robustness checks for v1: grouped 5-fold cross-validation + subgroup breakdowns.

One train/test split can be lucky. Here every match is assigned to one of 5
folds (stratified by competition). For each fold k we train on 3 folds,
early-stop on fold k+1 and predict fold k, with the same features and settings
as train_v1.py. Every non-penalty shot then has an out-of-fold prediction, and
we compare it with StatsBomb's xG:
  - per fold: is the gain over StatsBomb stable?
  - per subgroup (gender, competition, era, shot type, body part, situation):
    does the model hold up everywhere, or only on average?

Gains are StatsBomb log loss minus ours (positive = ours better), with 95%
CIs from 1,000 match-level bootstrap resamples.

Writes data/oof_v1.parquet, reports/robustness.json, reports/robustness.md,
reports/robustness_calibration.png.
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
from model.eval_v2 import bootstrap
from model.features import context, freeze_frame_features, geometry, modelled
from model.train_v1 import PARAMS

ROOT = Path(__file__).resolve().parents[2]
DATA, REPORTS = ROOT / "data", ROOT / "reports"
K, SEED, MIN_GROUP = 5, 7, 400


def assign_folds(df):
    rng = np.random.default_rng(SEED)
    fold = {}
    for _, g in df.groupby("competition"):
        ids = g.match_id.unique()
        rng.shuffle(ids)
        for i, m in enumerate(ids):
            fold[m] = i % K
    return df.match_id.map(fold).values


def ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def era(season):
    y = int(str(season)[:4])
    return "before 2000" if y < 2000 else "2000-2015" if y < 2016 else "2016 onwards"


def main():
    shots = pd.read_parquet(DATA / "shots.parquet")
    ff = pd.read_parquet(DATA / "freeze_frames.parquet")
    df = shots[modelled(shots)].reset_index(drop=True)
    X = pd.concat([geometry(df), context(df), freeze_frame_features(df, ff)], axis=1)
    y = df.is_goal.values.astype(float)
    df["fold"] = assign_folds(df)

    p_v1, p_base = np.zeros(len(df)), np.zeros(len(df))
    folds = []
    base_cols = ["distance", "angle", "log_distance"]
    for k in range(K):
        te, va = df.fold.values == k, df.fold.values == (k + 1) % K
        tr = ~te & ~va
        m = lgb.train(PARAMS, lgb.Dataset(X[tr], y[tr]), num_boost_round=5000,
                      valid_sets=[lgb.Dataset(X[va], y[va])], callbacks=[lgb.early_stopping(200, verbose=False)])
        p_v1[te] = m.predict(X[te], num_iteration=m.best_iteration)
        bl = LogisticRegression(C=1e6, max_iter=1000).fit(X.loc[tr, base_cols], y[tr])
        p_base[te] = bl.predict_proba(X.loc[te, base_cols])[:, 1]
        sb = te & df.statsbomb_xg.notna().values
        g, lo, hi = bootstrap(y[sb], df.statsbomb_xg.values[sb], p_v1[sb], df.match_id.values[sb], n=1000)
        folds.append({"fold": k, "n": int(te.sum()), "trees": m.best_iteration,
                      "v1": ll(y[te], p_v1[te]), "baseline": ll(y[te], p_base[te]),
                      "statsbomb": ll(y[sb], df.statsbomb_xg.values[sb]), "gain_vs_sb": g, "ci": [lo, hi]})
        print(f"fold {k}: n={te.sum():5d} trees={m.best_iteration:3d} v1 {folds[-1]['v1']:.4f} "
              f"SB {folds[-1]['statsbomb']:.4f} gain {g:+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)

    # StatsBomb xG recalibrated out-of-fold (a * logit + b fitted on the training folds), so that the
    # comparison below measures ranking quality, not just StatsBomb predicting too few goals
    has_all = df.statsbomb_xg.notna().values
    z_sb = np.log(np.clip(df.statsbomb_xg.fillna(0.1).values, 1e-6, 1 - 1e-6) /
                  (1 - np.clip(df.statsbomb_xg.fillna(0.1).values, 1e-6, 1 - 1e-6)))
    p_sbr = np.full(len(df), np.nan)
    for k in range(K):
        te = (df.fold.values == k) & has_all
        tr = (df.fold.values != k) & has_all
        lr = LogisticRegression(C=1e6).fit(z_sb[tr, None], y[tr])
        p_sbr[te] = lr.predict_proba(z_sb[te, None])[:, 1]
    df["p_sb_recal"] = p_sbr

    df["p_v1"], df["p_base"] = p_v1, p_base
    df[["shot_id", "match_id", "fold", "p_v1", "p_base"]].to_parquet(DATA / "oof_v1.parquet", index=False)
    has = df.statsbomb_xg.notna().values
    overall = {"n": int(len(df)), "v1": scores(y, p_v1), "baseline": scores(y, p_base),
               "statsbomb": scores(y[has], df.statsbomb_xg.values[has]),
               "gain_vs_sb": bootstrap(y[has], df.statsbomb_xg.values[has], p_v1[has], df.match_id.values[has], n=1000),
               "statsbomb_recalibrated": scores(y[has], p_sbr[has]),
               "gain_vs_sb_recal": bootstrap(y[has], p_sbr[has], p_v1[has], df.match_id.values[has], n=1000)}
    print(f"StatsBomb xG recalibrated out-of-fold: log loss {overall['statsbomb_recalibrated']['log_loss']:.4f}, "
          f"AUC {overall['statsbomb_recalibrated']['auc']:.4f} vs v1 AUC {overall['v1']['auc']:.4f} | "
          f"v1 gain over recalibrated SB {overall['gain_vs_sb_recal'][0]:+.4f} "
          f"[{overall['gain_vs_sb_recal'][1]:+.4f}, {overall['gain_vs_sb_recal'][2]:+.4f}]")
    gains = [f["gain_vs_sb"] for f in folds]
    print(f"\nall out-of-fold shots: v1 {overall['v1']['log_loss']:.4f} | SB {overall['statsbomb']['log_loss']:.4f} | "
          f"gain {overall['gain_vs_sb'][0]:+.4f} [{overall['gain_vs_sb'][1]:+.4f}, {overall['gain_vs_sb'][2]:+.4f}] | "
          f"per-fold gain mean {np.mean(gains):+.4f}, sd {np.std(gains, ddof=1):.4f}, "
          f"min {min(gains):+.4f}, max {max(gains):+.4f}")

    # ---------- subgroups ----------
    df["era"] = df.season.map(era)
    df["body"] = np.where(df.body_part == "Head", "header", "foot/other")
    df["situation"] = df.play_pattern.where(df.play_pattern.isin(
        ["Regular Play", "From Counter", "From Corner", "From Free Kick", "From Throw In"]), "Other")
    df["comp"] = df.competition.where(df.competition.map(df.competition.value_counts()) >= MIN_GROUP, "other (small)")
    groups = {"gender": "gender", "era": "era", "shot type": "shot_type", "body part": "body",
              "situation": "situation", "competition": "comp"}
    sub = []
    for label, col in groups.items():
        for val, g in df[has].groupby(col):
            if len(g) < MIN_GROUP:
                continue
            yy = g.is_goal.values.astype(float)
            gain = bootstrap(yy, g.statsbomb_xg.values, g.p_v1.values, g.match_id.values, n=1000)
            gr = bootstrap(yy, g.p_sb_recal.values, g.p_v1.values, g.match_id.values, n=1000)
            sub.append({"group": label, "value": val, "n": len(g), "goal_rate": yy.mean(),
                        "mean_v1": g.p_v1.mean(), "mean_sb": g.statsbomb_xg.mean(),
                        "ll_v1": ll(yy, g.p_v1.values), "ll_sb": ll(yy, g.statsbomb_xg.values),
                        "gain": gain[0], "ci_lo": gain[1], "ci_hi": gain[2],
                        "gain_recal": gr[0], "recal_lo": gr[1], "recal_hi": gr[2]})
    S = pd.DataFrame(sub)
    S["verdict"] = np.where(S.ci_lo > 0, "v1 better", np.where(S.ci_hi < 0, "StatsBomb better", "no clear difference"))
    S["verdict_recal"] = np.where(S.recal_lo > 0, "v1 better", np.where(S.recal_hi < 0, "StatsBomb better",
                                                                         "no clear difference"))

    # ---------- write ----------
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "robustness.json").write_text(json.dumps(
        {"folds": folds, "overall": overall, "per_fold_gain": {"mean": float(np.mean(gains)),
         "sd": float(np.std(gains, ddof=1)), "min": min(gains), "max": max(gains)},
         "subgroups": S.to_dict("records")}, indent=2))
    lines = ["# Robustness: grouped 5-fold cross-validation (v1 vs StatsBomb xG)", "",
             f"All {len(df):,} shots (no penalties, no direct corners) get an out-of-fold prediction. Gain = StatsBomb log loss minus v1 "
             "log loss (positive = v1 better), 95% match-bootstrap CI.", "",
             "## Per fold", "", "| fold | shots | v1 | StatsBomb | baseline | gain | 95% CI |", "|---|---|---|---|---|---|---|"]
    for f in folds:
        lines.append(f"| {f['fold']} | {f['n']:,} | {f['v1']:.4f} | {f['statsbomb']:.4f} | {f['baseline']:.4f} | "
                     f"{f['gain_vs_sb']:+.4f} | {f['ci'][0]:+.4f} to {f['ci'][1]:+.4f} |")
    o = overall
    lines += [f"| **all** | {o['n']:,} | {o['v1']['log_loss']:.4f} | {o['statsbomb']['log_loss']:.4f} | "
              f"{o['baseline']['log_loss']:.4f} | {o['gain_vs_sb'][0]:+.4f} | "
              f"{o['gain_vs_sb'][1]:+.4f} to {o['gain_vs_sb'][2]:+.4f} |", "",
              f"Per-fold gain: mean {np.mean(gains):+.4f}, sd {np.std(gains, ddof=1):.4f}, "
              f"range {min(gains):+.4f} to {max(gains):+.4f}.", "",
              "## Calibration vs ranking", "",
              "StatsBomb's public xG predicts slightly too few goals. To separate that from ranking quality, "
              "StatsBomb xG is recalibrated out-of-fold (a·logit + b, fitted on the training folds) and compared again.", "",
              "| | log loss | AUC |", "|---|---|---|",
              f"| v1 | {o['v1']['log_loss']:.4f} | {o['v1']['auc']:.4f} |",
              f"| StatsBomb xG | {o['statsbomb']['log_loss']:.4f} | {o['statsbomb']['auc']:.4f} |",
              f"| StatsBomb xG, recalibrated | {o['statsbomb_recalibrated']['log_loss']:.4f} | "
              f"{o['statsbomb_recalibrated']['auc']:.4f} |", "",
              f"v1 gain over recalibrated StatsBomb: {o['gain_vs_sb_recal'][0]:+.4f} "
              f"({o['gain_vs_sb_recal'][1]:+.4f} to {o['gain_vs_sb_recal'][2]:+.4f}).", "",
              "## Subgroups", "",
              "Gain vs StatsBomb as published, and vs StatsBomb recalibrated.", "",
              "| group | value | shots | goal rate | mean v1 | mean SB | gain | 95% CI | verdict | gain vs recal. | 95% CI | verdict |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in S.itertuples():
        lines.append(f"| {r.group} | {r.value} | {r.n:,} | {r.goal_rate:.3f} | {r.mean_v1:.3f} | {r.mean_sb:.3f} | "
                     f"{r.gain:+.4f} | {r.ci_lo:+.4f} to {r.ci_hi:+.4f} | {r.verdict} | "
                     f"{r.gain_recal:+.4f} | {r.recal_lo:+.4f} to {r.recal_hi:+.4f} | {r.verdict_recal} |")
    (REPORTS / "robustness.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, gval in zip(axes, ["male", "female"]):
        g = df[has & (df.gender == gval).values]
        ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
        for name, p in [("v1 (out-of-fold)", g.p_v1), ("StatsBomb xG", g.statsbomb_xg)]:
            frac, mean = calibration_curve(g.is_goal, p, n_bins=15, strategy="quantile")
            ax.plot(mean, frac, marker="o", ms=4, label=name)
        ax.set(title=f"{gval} ({len(g):,} shots)", xlabel="predicted P(goal)", ylabel="observed goal rate",
               xlim=(0, 1), ylim=(0, 1))
        ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "robustness_calibration.png", dpi=130)
    print("\n" + S[["group", "value", "n", "gain", "ci_lo", "ci_hi", "verdict", "gain_recal", "recal_lo", "recal_hi",
                    "verdict_recal"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
