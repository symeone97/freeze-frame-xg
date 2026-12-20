"""What does PFF tracking add? Clean test on World Cup 2022 shots.

Uses models/xg_v1_noWC22.txt (v1 retrained without any WC2022 match), so
every shot here is unseen. Context (body part, play pattern, assist, ...)
comes from the matched StatsBomb shot. Two questions:

Q1  Complete snapshots. Same model, three ways of describing the players:
      sb_frame      StatsBomb freeze frame (what the model was trained on)
      pff_all22     PFF snapshot, all 21 other players
      pff_sblike    PFF snapshot cut to the area StatsBomb frames usually cover
                    (players no more than 15 yd behind the shooter)
    No fitting at all, so this is a pure out-of-sample comparison.

Q2  Movement. On shots whose tracking frame is reliable (vel_ok), we fit a
    small correction on top of the model, using leave-games-out
    cross-validation (8 folds grouped by game):
      recal         a * logit(base) + b             (calibration only)
      + velocity    + keeper/defender/shooter movement + "physics with momentum"
      + height      + ball height at the shot
      + both
    Every gain is measured against "recal", so it isn't just recalibration.

Writes reports/pff_metrics.json.
"""
import sys
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: so this file also runs on its own
from model.baseline import scores
from model.eval_v2 import bootstrap
from model.features import YD, context, freeze_frame_features, geometry

ROOT = Path(__file__).resolve().parents[2]
DATA, REPORTS = ROOT / "data", ROOT / "reports"
GOAL = np.array([52.5, 0.0])
TAU = 0.3          # seconds of momentum used for the "physics with momentum" feature
L2 = 10.0


def to_sb(x, y):
    return 120 - (52.5 - x) / YD, 40 - y / YD


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def frames_for(sb_rows, F, set_rows, mode, shift=None):
    """Build (shots, ff) in StatsBomb format from PFF players. shift: seconds to extrapolate with velocity."""
    pe = dict(zip(set_rows.shot_id, set_rows.pe_id))
    shots = sb_rows.copy()
    ff_rows = []
    for i, r in shots.iterrows():
        f = F[F.pe_id == pe[r.shot_id]]
        sh = f[f.is_shooter]
        if len(sh):
            shots.loc[i, ["x", "y"]] = to_sb(sh.x.iloc[0], sh.y.iloc[0])
        others = f[~f.is_shooter]
        x, y = others.x.values.copy(), others.y.values.copy()
        if shift is not None:
            x = x + np.nan_to_num(others.vx.values) * shift
            y = y + np.nan_to_num(others.vy.values) * shift
        xs, ys = to_sb(x, y)
        keep = np.ones(len(xs), bool) if mode == "all22" else xs >= shots.loc[i, "x"] - 15
        for a, b, t, k in zip(xs[keep], ys[keep], others.teammate.values[keep], others.is_keeper.values[keep]):
            ff_rows.append({"shot_id": r.shot_id, "x": a, "y": b, "teammate": bool(t), "is_keeper": bool(k),
                            "position": None})
    return shots, pd.DataFrame(ff_rows)


def predict(model, shots, ff):
    X = pd.concat([geometry(shots), context(shots), freeze_frame_features(shots, ff)], axis=1)
    return model.predict(X[model.feature_name()]), X


def movement_features(set_rows, F):
    out = []
    for pe in set_rows.pe_id:
        f = F[F.pe_id == pe]
        sh = f[f.is_shooter]
        s = sh[["x", "y"]].values[0] if len(sh) else np.array([GOAL[0] - 15, 0.0])
        e = (GOAL - s) / max(np.linalg.norm(GOAL - s), 1e-3)
        n = np.array([-e[1], e[0]])
        gk = f[f.is_keeper & ~f.teammate]
        row = {}
        if len(gk):
            v = gk[["vx", "vy"]].values[0]
            to_s = s - gk[["x", "y"]].values[0]
            to_s = to_s / max(np.linalg.norm(to_s), 1e-3)
            row.update(gk_speed=np.hypot(*v), gk_advance=v @ to_s, gk_lateral=abs(v @ n))
        opp = f[~f.teammate & ~f.is_keeper]
        d = np.hypot(opp.x - s[0], opp.y - s[1])
        near = opp[d < 6]
        if len(near):
            u = (s - near[["x", "y"]].values)
            u = u / np.linalg.norm(u, axis=1, keepdims=True).clip(1e-3)
            row["def_closing"] = float(np.max((near[["vx", "vy"]].values * u).sum(1)))
        else:
            row["def_closing"] = 0.0
        row["shooter_speed"] = float(np.hypot(*sh[["vx", "vy"]].values[0])) if len(sh) else np.nan
        out.append(row)
    return pd.DataFrame(out, index=set_rows.index)


def fit_offset_logit(off, X, y, l2=L2):
    """min mean logloss(a*off + b + Xw) + l2/(2n)|w|^2"""
    n, k = X.shape

    def f(theta):
        a, b, w = theta[0], theta[1], theta[2:]
        z = a * off + b + X @ w
        p = 1 / (1 + np.exp(-z))
        loss = np.mean(np.logaddexp(0, z) - y * z) + l2 / (2 * n) * (w @ w)
        g = p - y
        return loss, np.concatenate([[np.mean(g * off), np.mean(g)], X.T @ g / n + l2 / n * w])
    return minimize(f, np.r_[1.0, 0.0, np.zeros(k)], jac=True, method="L-BFGS-B").x


def cv_predict(off, X, y, groups, folds=8):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(folds).split(X, y, groups):
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        th = fit_offset_logit(off[tr], (X[tr] - mu) / sd, y[tr])
        z = th[0] * off[te] + th[1] + ((X[te] - mu) / sd) @ th[2:]
        p[te] = 1 / (1 + np.exp(-z))
    return p


def main():
    S = pd.read_parquet(DATA / "pff_set.parquet")
    F = pd.read_parquet(DATA / "pff_frames.parquet")
    sb = pd.read_parquet(DATA / "shots.parquet").set_index("shot_id", drop=False)
    sbff = pd.read_parquet(DATA / "freeze_frames.parquet")
    model = lgb.Booster(model_file=str(ROOT / "models" / "xg_v1_noWC22.txt"))
    R = {}

    # ---------------- Q1: complete snapshots, no fitting ----------------
    A = S[S.match_ok].reset_index(drop=True)
    rows = sb.loc[A.shot_id].reset_index(drop=True)
    y, games = A.is_goal.values.astype(float), A.game_id.values
    preds = {"statsbomb_xg": rows.statsbomb_xg.values}
    preds["sb_frame"], _ = predict(model, rows, sbff[sbff.shot_id.isin(A.shot_id)])
    for mode in ["all22", "sblike"]:
        s2, f2 = frames_for(rows, F, A, mode)
        preds[f"pff_{mode}"], _ = predict(model, s2, f2)
    R["q1"] = {k: scores(y, v) for k, v in preds.items()}
    R["q1_bootstrap_vs_sb_frame"] = {k: bootstrap(y, preds["sb_frame"], v, games) for k, v in preds.items()
                                     if k != "sb_frame"}
    print(f"Q1: complete snapshots, {len(A)} WC2022 shots, {int(y.sum())} goals (model never saw WC2022)")
    print(pd.DataFrame(R["q1"]).T[["log_loss", "brier", "auc", "mean_pred"]].round(4).to_string())
    for k, (g, lo, hi) in R["q1_bootstrap_vs_sb_frame"].items():
        print(f"  {k:>14} vs sb_frame: {g:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    # ---------------- Q2: movement, leave-games-out CV ----------------
    B = S[S.match_ok & S.vel_ok].reset_index(drop=True)
    rows = sb.loc[B.shot_id].reset_index(drop=True)
    y, games = B.is_goal.values.astype(float), B.game_id.values
    s_static, f_static = frames_for(rows, F, B, "sblike")
    base, Xs = predict(model, s_static, f_static)
    s_mov, f_mov = frames_for(rows, F, B, "sblike", shift=TAU)
    Xm = freeze_frame_features(s_mov, f_mov)
    mv = movement_features(B, F)
    mv["d_physics_xg"] = Xm.physics_xg.values - Xs.physics_xg.values
    mv["d_gk_beat"] = Xm.gk_beat_frac.values - Xs.gk_beat_frac.values
    mv["d_open_goal"] = Xm.open_goal_frac_all.values - Xs.open_goal_frac_all.values
    mv = mv.fillna(mv.median())
    z = np.where(B.event_ball_z.notna(), B.event_ball_z, B.ball_z)
    height = pd.DataFrame({"ball_z": np.nan_to_num(z, nan=np.nanmedian(z))})
    height["ball_raised"] = (height.ball_z > 0.5).astype(float)

    off = logit(base)
    sets = {"recal": np.zeros((len(y), 0)), "+velocity": mv.values, "+height": height.values,
            "+velocity+height": np.c_[mv.values, height.values]}
    P2 = {"base (no fit)": base}
    for k, X in sets.items():
        P2[k] = cv_predict(off, X, y, games)
    R["q2_features"] = list(mv.columns) + list(height.columns)
    R["q2"] = {k: scores(y, v) for k, v in P2.items()}
    R["q2_bootstrap_vs_recal"] = {k: bootstrap(y, P2["recal"], v, games) for k, v in P2.items() if k != "recal"}
    print(f"\nQ2: movement, {len(B)} shots with reliable tracking, {int(y.sum())} goals, 8-fold leave-games-out CV")
    print(pd.DataFrame(R["q2"]).T[["log_loss", "brier", "auc", "mean_pred"]].round(4).to_string())
    for k, (g, lo, hi) in R["q2_bootstrap_vs_recal"].items():
        print(f"  {k:>18} vs recal: {g:+.4f} [{lo:+.4f}, {hi:+.4f}]")

    # direction of each movement effect (full-data fit, standardised features), for interpretation
    X = np.c_[mv.values, height.values]
    mu, sd = X.mean(0), X.std(0) + 1e-9
    th = fit_offset_logit(off, (X - mu) / sd, y)
    R["q2_coefficients_per_sd"] = dict(zip(R["q2_features"], np.round(th[2:], 3).tolist()))
    print("\nfull-data coefficients (log-odds per 1 SD):", R["q2_coefficients_per_sd"])
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "pff_metrics.json").write_text(json.dumps(R, indent=2))


if __name__ == "__main__":
    main()
