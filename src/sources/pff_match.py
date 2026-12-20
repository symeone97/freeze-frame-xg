"""Match PFF World Cup 2022 shots to the same shots in StatsBomb open data.

Games are matched on date and the two team names. Shots inside a game are
matched on period, shooting team and game clock (within MAX_DT seconds); the
shooter's surname is checked as a sanity signal. Writes
data/pff_sb_match.parquet with pe_id <-> shot_id plus the match quality.
"""
import sys
import json
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: so this file also runs on its own
from model.features import YD

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
MAX_DT = 6.0
ALIAS = {"korea republic": "south korea", "ir iran": "iran", "usa": "united states"}


def norm(s):
    s = unicodedata.normalize("NFKD", str(s)).encode("ascii", "ignore").decode().lower().strip()
    return ALIAS.get(s, s)


def main():
    S = pd.read_parquet(DATA / "pff_shots.parquet")
    P = pd.read_parquet(DATA / "pff_players.parquet")
    sb = pd.read_parquet(DATA / "shots.parquet")
    sb = sb[(sb.competition == "FIFA World Cup") & (sb.season == "2022")].copy()
    sb["t"] = sb.minute * 60 + sb.second
    sb["team_n"] = sb.team.map(norm)
    sb_games = sb.groupby("match_id").agg(date=("match_date", "first"), teams=("team_n", lambda t: frozenset(t)))

    meta = {}
    for f in (ROOT / "data" / "pff" / "Metadata").glob("*.json"):
        m = json.loads(f.read_text(encoding="utf-8"))[0]
        meta[int(m["id"])] = (m["date"][:10], frozenset({norm(m["homeTeam"]["name"]), norm(m["awayTeam"]["name"])}))
    game_map = {}
    for g, (date, teams) in meta.items():
        cand = sb_games[(sb_games.date == date) & sb_games.teams.apply(lambda t: t <= teams)]
        if len(cand) == 1:
            game_map[g] = cand.index[0]
    print(f"games matched: {len(game_map)}/{len(meta)}")

    shooter_x = P[P.is_shooter].set_index("pe_id")[["x", "y"]]
    rows = []
    for _, s in S.iterrows():
        mid = game_map.get(s.game_id)
        if mid is None:
            continue
        c = sb[(sb.match_id == mid) & (sb.period == s.period) & (sb.team_n == norm(s.team))]
        if c.empty:
            continue
        dt = (c.t - s.game_clock).abs()
        j = dt.idxmin()
        if dt[j] > MAX_DT:
            continue
        r = c.loc[j]
        sur_pff = norm(s.shooter).split()[-1] if s.shooter else ""
        name_ok = bool(sur_pff) and sur_pff in norm(r.player)
        # location check: SB shot location vs PFF shooter position, in metres
        loc_err = np.nan
        if s.pe_id in shooter_x.index:
            px, py = shooter_x.loc[s.pe_id]
            sx, sy = 120 - (52.5 - px) / YD, 40 - py / YD
            loc_err = float(np.hypot(sx - r.x, sy - r.y) * YD)
        rows.append({"pe_id": s.pe_id, "shot_id": r.shot_id, "sb_match_id": mid, "dt": float(dt[j]),
                     "name_ok": name_ok, "loc_err_m": loc_err,
                     "goal_agree": int(s.is_goal) == int(r.is_goal)})
    M = pd.DataFrame(rows)
    # one PFF shot per SB shot: keep the closest in time
    M = M.sort_values("dt").drop_duplicates("shot_id").drop_duplicates("pe_id")
    M.to_parquet(DATA / "pff_sb_match.parquet", index=False)
    nonpen = S.setpiece != "P"
    print(f"PFF shots matched: {len(M)}/{len(S)} (non-penalty {S[nonpen].pe_id.isin(M.pe_id).sum()}/{nonpen.sum()}) "
          f"of {len(sb)} SB WC2022 shots")
    print(f"name agrees {M.name_ok.mean():.1%} | goal label agrees {M.goal_agree.mean():.1%} | "
          f"location error median {M.loc_err_m.median():.2f} m, 90th pct {M.loc_err_m.quantile(.9):.2f} m | "
          f"|dt| median {M.dt.median():.1f}s")


if __name__ == "__main__":
    main()
