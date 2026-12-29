"""Grouped 5-fold cross-validation for v2 and the blend (robustness.py covers v1 only).

The blend is the model the tool shows, so its gain over StatsBomb should not rest on
one test split. Same folds as robustness.py: for each fold k, train v2 hybrid on 3
folds, early-stop on fold k+1, predict fold k (left/right flip averaged, mean of the
seeds, as in train_v2.py). The blend is the mean log-odds of that and the out-of-fold
v1 (data/oof_v1.parquet, from robustness.py).

The inputs keep the scaling constants of data/v2_dataset.npz (means and spreads of the
fixed training split: no labels, no per-fold refit).

  python robustness_v2.py                      all folds, 3 at a time, then the report
  python robustness_v2.py --folds 2 --jobs 1   one fold only (saved; no report until all are there)

Writes data/oof_v2_fold<k>_s<seed>.npy, data/oof_v2.parquet, reports/robustness_v2.json.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: so this file also runs on its own
from model.baseline import scores
from model.eval_v2 import bootstrap, logit
from model.features import modelled
from model.robustness import K, assign_folds

ROOT = Path(__file__).resolve().parents[2]
DATA, REPORTS = ROOT / "data", ROOT / "reports"


def frame():
    shots = pd.read_parquet(DATA / "shots.parquet")
    df = shots[modelled(shots)].reset_index(drop=True)
    df["fold"] = assign_folds(df)
    return df


def part(k, seed):
    return DATA / f"oof_v2_fold{k}_s{seed}.npy"


def train_part(k, seed, threads):
    import torch
    from model import train_v2
    torch.set_num_threads(threads)
    D = train_v2.load("hybrid")
    fold = frame().fold.values
    assert len(fold) == len(D["y"]), "data/v2_dataset.npz is not the current shot set: rerun v2_data"
    D["split"] = np.where(fold == k, "test", np.where(fold == (k + 1) % K, "val", "train"))
    model, best = train_v2.train_one(D, seed, dict(train_v2.DEFAULT_CFG), log=lambda m: print(m, flush=True))
    np.save(part(k, seed), train_v2.predict(model, D, np.where(fold == k)[0], "cpu"))
    print(f"fold {k} seed {seed}: best early-stopping log loss {best:.4f}", flush=True)


def report(seeds):
    df = frame()
    z = np.load(DATA / "v2_dataset.npz")
    o = pd.read_parquet(DATA / "oof_v1.parquet")
    assert (df.shot_id.values == o.shot_id.values).all() and (df.shot_id.values == z["shot_id"]).all(), "row order mismatch"
    assert (df.fold.values == o.fold.values).all(), "folds differ from robustness.py"
    p2 = np.zeros(len(df))
    for k in range(K):
        p2[df.fold.values == k] = np.mean([np.load(part(k, s)) for s in seeds], 0)
    p1 = o.p_v1.values
    P = {"v1": p1, "v2_hybrid": p2, "blend": 1 / (1 + np.exp(-(logit(p1) + logit(p2)) / 2))}
    pd.DataFrame({"shot_id": df.shot_id, "match_id": df.match_id, "fold": df.fold, **{f"p_{k}": v for k, v in P.items()}}
                 ).to_parquet(DATA / "oof_v2.parquet", index=False)
    y, sb, m = df.is_goal.values.astype(float), df.statsbomb_xg.values, df.match_id.values
    P["statsbomb_xg"] = sb
    pairs = [("statsbomb_xg", "v1"), ("statsbomb_xg", "v2_hybrid"), ("statsbomb_xg", "blend"), ("v1", "blend")]

    def block(ix):
        ix = ix & ~np.isnan(sb)
        return {"scores": {k: scores(y[ix], v[ix]) for k, v in P.items()},
                "gain": {f"{b}_vs_{a}": bootstrap(y[ix], P[a][ix], P[b][ix], m[ix], n=1000) for a, b in pairs}}

    fk = (df.shot_type == "Free Kick").values
    wide = fk & ((df.y - 40).abs() > 18).values
    out = {"seeds": list(seeds), "overall": block(np.ones(len(df), bool)),
           "folds": [block(df.fold.values == k) for k in range(K)],
           "subgroups": {"men": block((df.gender == "male").values), "women": block((df.gender == "female").values),
                         "open play": block((df.shot_type == "Open Play").values),
                         "free kick, central (<= 18 yd off centre)": block(fk & ~wide),
                         "free kick, wide (> 18 yd off centre)": block(wide),
                         "without wide free kicks": block(~wide),
                         "from a corner (play pattern)": block((df.play_pattern == "From Corner").values)}}
    (REPORTS / "robustness_v2.json").write_text(json.dumps(out, indent=2))
    for name, b in [("all", out["overall"])] + [(f"fold {k}", b) for k, b in enumerate(out["folds"])] + list(out["subgroups"].items()):
        g = b["gain"]["blend_vs_statsbomb_xg"]
        print(f"{name:42} n={b['scores']['blend']['n']:6d} blend {b['scores']['blend']['log_loss']:.4f} "
              f"SB {b['scores']['statsbomb_xg']['log_loss']:.4f} gain {g[0]:+.4f} [{g[1]:+.4f}, {g[2]:+.4f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, nargs="+", default=list(range(K)))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--one", type=int, nargs=2, metavar=("FOLD", "SEED"), help="train one part (used internally)")
    a = ap.parse_args()
    if a.one:
        train_part(*a.one, a.threads)
        return
    todo = [(k, s) for s in a.seeds for k in a.folds if not part(k, s).exists()]     # finished parts are kept
    running = []
    while todo or running:
        while todo and len(running) < a.jobs:
            k, s = todo.pop(0)
            running.append(subprocess.Popen([sys.executable, "-u", __file__, "--one", str(k), str(s),
                                             "--threads", str(a.threads)]))
        done = running.pop(0)
        if done.wait() != 0:
            for p in running:
                p.terminate()
            raise SystemExit("a fold failed")
    if all(part(k, s).exists() for k in range(K) for s in a.seeds):
        report(a.seeds)


if __name__ == "__main__":
    main()
