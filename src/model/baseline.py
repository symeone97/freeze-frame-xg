"""Baseline xG: logistic regression on distance + angle (non-penalty shots).

Fits on train, picks nothing on val (no hyperparameters), reports on val and
test next to two references:
  - constant:      predict the training goal rate for every shot (the floor)
  - statsbomb_xg:  StatsBomb's own xG (the bar to aim for; it uses far more info)

Writes reports/baseline_metrics.json and reports/baseline_calibration.png.
"""
import sys
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: so this file also runs on its own
from model.features import geometry

ROOT = Path(__file__).resolve().parents[2]
DATA, REPORTS = ROOT / "data", ROOT / "reports"
FEATURES = ["distance", "angle", "log_distance"]


def scores(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"log_loss": log_loss(y, p), "brier": brier_score_loss(y, p),
            "auc": roc_auc_score(y, p), "mean_pred": float(p.mean()),
            "goal_rate": float(y.mean()), "n": int(len(y))}


def main():
    REPORTS.mkdir(exist_ok=True)
    shots = pd.read_parquet(DATA / "shots.parquet")
    pens = shots[shots.shot_type == "Penalty"]
    df = shots[shots.shot_type != "Penalty"].copy()
    df = df.join(geometry(df))

    train = df[df.split == "train"]
    model = LogisticRegression(C=1e6, max_iter=1000).fit(train[FEATURES], train.is_goal)
    coef = dict(zip(FEATURES, model.coef_[0].round(4)))
    print("coefficients:", coef, "intercept:", round(model.intercept_[0], 4))

    results = {"coefficients": coef,
               "penalty_conversion_train": float(pens[pens.split == "train"].is_goal.mean())}
    base_rate = train.is_goal.mean()
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.plot([0, 1], [0, 1], ls="--", c="grey", lw=1)
    for split in ["val", "test"]:
        d = df[df.split == split]
        preds = {"constant": np.full(len(d), base_rate),
                 "baseline_dist_angle": model.predict_proba(d[FEATURES])[:, 1]}
        has_sb = d.statsbomb_xg.notna()
        results[split] = {k: scores(d.is_goal.values, v) for k, v in preds.items()}
        results[split]["statsbomb_xg"] = scores(d.is_goal[has_sb].values, d.statsbomb_xg[has_sb].values)
        if split == "test":
            for name, p in [("baseline (distance+angle)", preds["baseline_dist_angle"]),
                            ("StatsBomb xG", d.statsbomb_xg.fillna(base_rate).values)]:
                frac, mean = calibration_curve(d.is_goal, p, n_bins=12, strategy="quantile")
                ax.plot(mean, frac, marker="o", ms=4, label=name)

    ax.set(xlabel="predicted P(goal)", ylabel="observed goal rate",
           title="Calibration on test set (non-penalty shots)", xlim=(0, 0.8), ylim=(0, 0.8))
    ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS / "baseline_calibration.png", dpi=130)
    (REPORTS / "baseline_metrics.json").write_text(json.dumps(results, indent=2))

    for split in ["val", "test"]:
        print(f"\n{split}:")
        print(pd.DataFrame(results[split]).T.round(4).to_string())


if __name__ == "__main__":
    main()
