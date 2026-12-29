"""xG per player: who scores more (or less) than their chances say, and is it real skill?

Input: data/shots.parquet + data/oof_v1.parquet (out-of-fold v1 xG from
robustness.py, so no shot is scored by a model that trained on it).
Non-penalty shots only; penalties are counted separately.

1. Raw totals per player: shots, goals, xG, goals - xG, xG per shot
   (how good the player's chances are).
2. Finishing skill with shrinkage. Model: P(goal) = sigmoid(logit(xG) + b_player),
   b_player ~ Normal(0, 1/lambda). A player with few shots is pulled towards 0
   (= average finisher); only a long, consistent record moves b far from 0.
   lambda is chosen by predicting the *second half* of every player's career
   from the *first half* (chronological), so it is set by what actually repeats.
3. Repeatability: correlation of (goals - xG) per shot between the two halves.

Name collisions: StatsBomb open data has no player id in our extract, so
players are keyed by full name + gender (collisions are very rare).

Writes reports/players.csv and reports/players.md.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: so this file also runs on its own
from model.features import modelled

ROOT = Path(__file__).resolve().parents[2]
DATA, REPORTS = ROOT / "data", ROOT / "reports"
LAMBDAS = [1, 3, 10, 30, 100, 300, 1000, 3000]
MIN_SHOTS = 100


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def fit_b(off, y, g, n_groups, lam, iters=30):
    """Per-group intercept b on top of an offset, ridge penalty lam (Newton, all groups at once)."""
    b = np.zeros(n_groups)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(off + b[g])))
        grad = np.bincount(g, y - p, n_groups) - lam * b
        hess = np.bincount(g, p * (1 - p), n_groups) + lam
        b += grad / hess
    p = 1 / (1 + np.exp(-(off + b[g])))
    se = 1 / np.sqrt(np.bincount(g, p * (1 - p), n_groups) + lam)
    return b, se


def logloss(y, z):
    return float(np.mean(np.logaddexp(0, z) - y * z))


def main():
    s = pd.read_parquet(DATA / "shots.parquet")
    o = pd.read_parquet(DATA / "oof_v1.parquet")[["shot_id", "p_v1"]]
    pens = s[s.shot_type == "Penalty"].groupby(["player", "gender"]).agg(pens=("shot_id", "size"),
                                                                        pen_goals=("is_goal", "sum"))
    d = s[modelled(s)].merge(o, on="shot_id")
    d = d.sort_values(["match_date", "match_id", "period", "minute", "second"]).reset_index(drop=True)
    d["key"] = d.player + " | " + d.gender
    keys = d.key.unique()
    g = pd.Series(np.arange(len(keys)), index=keys).loc[d.key].values
    y, off = d.is_goal.values.astype(float), logit(d.p_v1.values)

    # ---- choose lambda: first half of each career -> second half ----
    rank = d.groupby("key").cumcount()
    size = d.groupby("key").key.transform("size")
    first = (rank < size // 2).values
    second = ~first & (size >= 2).values
    cv = {}
    for lam in LAMBDAS:
        b, _ = fit_b(off[first], y[first], g[first], len(keys), lam)
        cv[lam] = logloss(y[second], off[second] + b[g[second]])
    base_ll = logloss(y[second], off[second])
    lam = min(cv, key=cv.get)
    print(f"held-out log loss on second halves: xG only {base_ll:.5f}; with finishing skill "
          + ", ".join(f"lambda={k}: {v:.5f}" for k, v in cv.items()))
    print(f"chosen lambda = {lam} (prior sd of skill = {1 / np.sqrt(lam):.3f} log-odds)")

    # ---- repeatability of raw over/under-performance ----
    halves = d.assign(h=np.where(first, "a", "b"), r=y - d.p_v1.values, q=d.p_v1.values)
    rep = halves.groupby(["key", "h"]).agg(n=("r", "size"), r=("r", "mean"), q=("q", "mean")).unstack()
    rep = rep[(rep["n"]["a"] >= 50) & (rep["n"]["b"] >= 50)]
    rep_corr = float(np.corrcoef(rep["r"]["a"], rep["r"]["b"])[0, 1])
    qual_corr = float(np.corrcoef(rep["q"]["a"], rep["q"]["b"])[0, 1])     # chance quality, for contrast
    print(f"split-half correlation, players with >=50 shots per half (n={len(rep)}): "
          f"(goals - xG)/shot {rep_corr:.2f} | xG per shot {qual_corr:.2f}")
    # held-out gain without the single biggest record, to see if one player drives it
    b1, _ = fit_b(off[first], y[first], g[first], len(keys), lam)
    loss0 = np.logaddexp(0, off[second]) - y[second] * off[second]
    z1 = off[second] + b1[g[second]]
    loss1 = np.logaddexp(0, z1) - y[second] * z1
    top = d.key.value_counts().index[0]
    not_top = (d.key.values[second] != top)
    gain_wo_top = float((loss0 - loss1)[not_top].mean())
    print(f"held-out gain without {top.split(' | ')[0]}: {gain_wo_top:+.5f}")

    # ---- final estimates on all shots ----
    b, se = fit_b(off, y, g, len(keys), lam)
    d["p_skill"] = 1 / (1 + np.exp(-(off + b[g])))
    P = d.groupby("key").agg(player=("player", "first"), gender=("gender", "first"),
                             teams=("team", lambda t: ", ".join(t.value_counts().index[:3])),
                             first=("match_date", "min"), last=("match_date", "max"),
                             shots=("shot_id", "size"), goals=("is_goal", "sum"), xg=("p_v1", "sum"),
                             xg_skill=("p_skill", "sum"))
    P["g_minus_xg"] = P.goals - P.xg
    P["xg_per_shot"] = P.xg / P.shots
    P["goals_per_shot"] = P.goals / P.shots
    # rough 95% band for goals - xG if the player were an average finisher
    var = d.assign(v=d.p_v1 * (1 - d.p_v1)).groupby("key").v.sum()
    P["luck_band"] = 1.96 * np.sqrt(var.loc[P.index])
    idx = pd.Series(np.arange(len(keys)), index=keys).loc[P.index].values
    P["skill_logodds"], P["skill_se"] = b[idx], se[idx]
    P["skill_goals_per_100"] = 100 * (P.xg_skill - P.xg) / P.shots     # extra goals per 100 shots from skill
    P = P.join(pens, on=["player", "gender"]).fillna({"pens": 0, "pen_goals": 0})
    P = P.sort_values("shots", ascending=False)
    REPORTS.mkdir(exist_ok=True)
    P.round(4).to_csv(REPORTS / "players.csv", index=False)

    # ---- markdown report ----
    q = P[P.shots >= MIN_SHOTS].copy()
    q["skill_lo"] = q.skill_logodds - 1.96 * q.skill_se
    q["skill_hi"] = q.skill_logodds + 1.96 * q.skill_se

    def table(df, cols, names):
        out = "| " + " | ".join(names) + " |\n|" + "---|" * len(names) + "\n"
        for _, r in df.iterrows():
            out += "| " + " | ".join(str(r[c]) for c in cols) + " |\n"
        return out

    def fmt(df):
        df = df.copy()
        df["xg"] = df.xg.round(1)
        df["g_minus_xg"] = df.g_minus_xg.map(lambda v: f"{v:+.1f}")
        df["luck_band"] = df.luck_band.map(lambda v: f"±{v:.1f}")
        df["xg_per_shot"] = df.xg_per_shot.round(3)
        df["skill"] = df.skill_goals_per_100.map(lambda v: f"{v:+.1f}")
        df["sig"] = np.where(df.skill_lo > 0, "above avg", np.where(df.skill_hi < 0, "below avg", "unclear"))
        df["years"] = df["first"].str[:4] + "–" + df["last"].str[:4]
        return df
    cols = ["player", "teams", "years", "shots", "goals", "xg", "g_minus_xg", "luck_band", "skill", "sig"]
    names = ["player", "teams", "years", "shots", "goals", "xG", "goals − xG", "luck band (avg finisher)",
             "skill: extra goals / 100 shots", "verdict"]
    md = ["# xG per player (StatsBomb open data, non-penalty shots)\n",
          f"xG per shot from v1, out-of-fold. Players with at least {MIN_SHOTS} shots: {len(q)} "
          f"(men {int((q.gender == 'male').sum())}, women {int((q.gender == 'female').sum())}).\n",
          "**How to read it**",
          "- **goals − xG**: raw over- or under-performance.",
          "- **luck band**: how far an *average* finisher with the same chances could land by luck alone (95%).",
          "- **skill**: the shrunk estimate of real finishing ability, as extra goals per 100 shots. "
          "It is pulled towards 0 unless the record is long and consistent.",
          "- **verdict**: whether the skill estimate's 95% interval excludes 0.\n",
          "**Does finishing skill repeat?**",
          f"- Using each player's first half of shots to predict their second half: xG alone {base_ll:.5f}, "
          f"xG + finishing skill {cv[lam]:.5f} (best lambda {lam}, prior sd {1 / np.sqrt(lam):.2f} log-odds).",
          f"  Without {top.split(' | ')[0]} the gain is {gain_wo_top:+.5f}, i.e. essentially nothing.",
          f"- Split-half correlation, {len(rep)} players with 50+ shots in each half: (goals − xG) per shot "
          f"{rep_corr:.2f}, but xG per shot (quality of chances) {qual_corr:.2f}.",
          "- So over- or under-performing xG is mostly luck and rarely repeats. Getting into good positions "
          "(xG per shot) is a far more stable trait.\n",
          "**Caveats**",
          "- Totals cover only the matches in StatsBomb open data, not whole careers. Coverage is very uneven: "
          "it includes all of Messi's La Liga seasons with Barcelona but only a few hundred of Ronaldo's shots.",
          "- The out-of-fold xG model was trained on other matches of the same players. Strong finishers "
          "are partly absorbed into xG, which makes their goals − xG slightly conservative "
          "(see Davis & Robberechts on xG biases).",
          "- No player ids in the extract: players are keyed by full name.\n"]
    for gender, label in [("male", "Men"), ("female", "Women")]:
        qq = fmt(q[q.gender == gender])
        md += [f"## {label}: best finishers (shrunk skill)\n",
               table(qq.sort_values("skill_goals_per_100", ascending=False).head(15), cols, names),
               f"## {label}: weakest finishers (shrunk skill)\n",
               table(qq.sort_values("skill_goals_per_100").head(10), cols, names),
               f"## {label}: best chances per shot (xG per shot)\n",
               table(qq.sort_values("xg_per_shot", ascending=False).head(10),
                     ["player", "teams", "shots", "xg_per_shot", "goals", "xg"],
                     ["player", "teams", "shots", "xG per shot", "goals", "xG"])]
    (REPORTS / "players.md").write_text("\n".join(md), encoding="utf-8")
    (REPORTS / "players_summary.json").write_text(json.dumps(
        {"lambda": lam, "cv": {str(k): v for k, v in cv.items()}, "xg_only": base_ll,
         "split_half_corr": rep_corr, "split_half_corr_xg_per_shot": qual_corr,
         "gain_without_top_player": gain_wo_top, "split_half_players": int(len(rep))}, indent=2))
    print(f"{len(P)} players, {len(q)} with >= {MIN_SHOTS} shots -> reports/players.csv, reports/players.md")


if __name__ == "__main__":
    main()
