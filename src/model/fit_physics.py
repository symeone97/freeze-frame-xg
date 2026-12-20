"""Fit the physics constants in features.DEFAULT_PHYS to data.

Objective: the log loss of the physics score alone, after a 2-parameter
logistic recalibration, on a random subset of the training shots
(non-penalty, with a freeze frame). Optimiser: Nelder-Mead. Positive
constants are fitted in log space.

Writes models/physics_params.json and prints the defaults and fitted values,
plus validation log loss for each, side by side.

  python fit_physics.py [n_train_shots=25000] [max_iter=400]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: so this file also runs on its own
from model.features import DEFAULT_PHYS, YD, _frame_chunk, _pad_frames, ball_speeds

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
FIT = ["ball_speed_foot", "ball_speed_head", "gk_react", "gk_speed", "gk_reach",
       "def_radius", "def_speed", "def_max_extra", "sigma_t", "sigma_d", "aim_corner"]
LINEAR = {"aim_corner"}          # everything else is positive -> log space


def to_theta(p):
    return np.array([p[k] if k in LINEAR else np.log(p[k]) for k in FIT])


def from_theta(t):
    return {k: float(v if k in LINEAR else np.exp(v)) for k, v in zip(FIT, t)}


class Problem:
    def __init__(self, shots, ff, chunk=5000):
        self.pos, self.mask, self.mate, self.keeper, _ = _pad_frames(shots, ff)
        self.S = np.stack([shots.x.values * YD, shots.y.values * YD], 1)
        self.body = shots.body_part.values
        self.y = shots.is_goal.values
        self.chunk = chunk

    def physics_xg(self, phys):
        speed = ball_speeds(self.body, phys)
        out = []
        for i in range(0, len(self.S), self.chunk):
            sl = slice(i, i + self.chunk)
            out.append(_frame_chunk(self.S[sl], self.pos[sl], self.mask[sl], self.mate[sl],
                                    self.keeper[sl], speed[sl], phys=phys)["physics_xg"])
        return np.concatenate(out)


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p)).reshape(-1, 1)


def recal_logloss(z, y, model=None):
    if model is None:
        model = LogisticRegression(C=1e6).fit(z, y)
    p = np.clip(model.predict_proba(z)[:, 1], 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()), model


def main(n_train=25000, max_iter=400):
    shots = pd.read_parquet(DATA / "shots.parquet")
    ff = pd.read_parquet(DATA / "freeze_frames.parquet")
    df = shots[(shots.shot_type != "Penalty") & shots.shot_id.isin(ff.shot_id)]
    tr = df[df.split == "train"].sample(n_train, random_state=0)
    va = df[df.split == "val"]
    P_tr, P_va = Problem(tr, ff), Problem(va, ff)

    calls, t0 = [0], time.time()

    def objective(theta):
        phys = from_theta(theta)
        loss, _ = recal_logloss(logit(P_tr.physics_xg(phys)), P_tr.y)
        calls[0] += 1
        if calls[0] % 20 == 0:
            print(f"  eval {calls[0]:4d}  train log loss {loss:.5f}  ({time.time() - t0:.0f}s)", flush=True)
        return loss

    base = {k: DEFAULT_PHYS[k] for k in FIT}
    start = objective(to_theta(base))
    print(f"defaults: train log loss {start:.5f}", flush=True)
    res = minimize(objective, to_theta(base), method="Nelder-Mead",
                   options={"maxiter": max_iter, "xatol": 1e-3, "fatol": 1e-6, "adaptive": True})
    fitted = from_theta(res.x)

    # validation: recalibrate on train, score on val
    rows = []
    for name, phys in [("defaults", base), ("fitted", fitted)]:
        tr_loss, m = recal_logloss(logit(P_tr.physics_xg(phys)), P_tr.y)
        va_loss, _ = recal_logloss(logit(P_va.physics_xg(phys)), P_va.y, m)
        rows.append({"params": name, "train_log_loss": tr_loss, "val_log_loss": va_loss})
    print("\n" + pd.DataFrame(rows).round(5).to_string(index=False))
    print("\n" + pd.DataFrame({"default": base, "fitted": fitted}).round(3).to_string())

    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "models" / "physics_params.json").write_text(json.dumps(
        {"params": {**DEFAULT_PHYS, **fitted}, "fit": rows, "n_train": n_train,
         "evals": calls[0], "converged": bool(res.success)}, indent=2))
    print("\nsaved models/physics_params.json")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))
