"""Combine PFF positions, PFF velocities and the StatsBomb match into one analysis set.

Positions come from PFF event data, which is PFF's curated snapshot at the
shot: it agrees with the StatsBomb shot location to ~1 m median. Velocities come
from the tracking file (pff_extract.py). They are kept only when that tracking
frame agrees with the event snapshot (vel_ok: median player displacement
<= VEL_OK_M), because ~17% of tracking frames are misaligned.

Output:
  data/pff_frames.parquet  per player: x, y (event data), vx, vy (tracking), roles
  data/pff_set.parquet     per non-penalty PFF shot matched to StatsBomb:
                           pe_id, shot_id, game_id, is_goal, ball_z, vel_ok, match_ok
Coordinates: metres, origin at pitch centre, shooting team attacks towards +x.
"""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: so this file also runs on its own
from model.features import YD

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
VEL_OK_M = 1.5
MATCH_OK_M = 3.0


def main():
    S = pd.read_parquet(DATA / "pff_shots.parquet")
    V = pd.read_parquet(DATA / "pff_players.parquet")
    M = pd.read_parquet(DATA / "pff_sb_match.parquet")
    sb = pd.read_parquet(DATA / "shots.parquet").set_index("shot_id")

    rows = []
    for g in S.game_id.unique():
        ev = json.loads((DATA / "pff" / "Event Data" / f"{g}.json").read_text(encoding="utf-8"))
        for e in ev:
            p = e.get("possessionEvents") or {}
            if p.get("possessionEventType") != "SH" or p.get("nonEvent"):
                continue
            sign = -1.0 if (e.get("stadiumMetadata") or {}).get("teamAttackingDirection") == "L" else 1.0
            shooter_home = bool((e.get("gameEvents") or {}).get("homeTeam"))
            for side, home in (("homePlayers", True), ("awayPlayers", False)):
                for q in e.get(side) or []:
                    rows.append({"pe_id": int(e["possessionEventId"]), "home": home, "jersey": str(q["jerseyNum"]),
                                 "player_id": q.get("playerId"), "x": sign * q["x"], "y": sign * q["y"],
                                 "teammate": home == shooter_home,
                                 "is_keeper": q.get("positionGroupType") == "GK",
                                 "is_shooter": q.get("playerId") == p.get("shooterPlayerId")})
    E = pd.DataFrame(rows)
    F = E.merge(V[["pe_id", "home", "jersey", "x", "y", "vx", "vy"]].rename(columns={"x": "tx", "y": "ty"}),
                on=["pe_id", "home", "jersey"], how="left")
    disp = np.hypot(F.x - F.tx, F.y - F.ty).groupby(F.pe_id).median()
    F = F.drop(columns=["tx", "ty"])
    F.to_parquet(DATA / "pff_frames.parquet", index=False)

    d = S[S.setpiece != "P"].merge(M, on="pe_id")
    sh = E[E.is_shooter].drop_duplicates("pe_id").set_index("pe_id")
    sbx = sb.loc[d.shot_id]
    ex, ey = sh.x.reindex(d.pe_id).values, sh.y.reindex(d.pe_id).values
    d["loc_err_event_m"] = np.hypot(120 - (52.5 - ex) / YD - sbx.x.values, 40 - ey / YD - sbx.y.values) * YD
    d["match_ok"] = d.name_ok & (d.loc_err_event_m <= MATCH_OK_M)
    d["vel_ok"] = d.pe_id.map(disp).le(VEL_OK_M).fillna(False)
    out = d[["pe_id", "shot_id", "game_id", "is_goal", "ball_z", "event_ball_z", "match_ok", "vel_ok",
             "loc_err_event_m", "dt"]]
    out.to_parquet(DATA / "pff_set.parquet", index=False)
    ok = out.match_ok
    print(f"non-penalty matched shots: {len(out)} | match_ok {ok.sum()} | match_ok & vel_ok {(ok & out.vel_ok).sum()} "
          f"| goals in match_ok {out[ok].is_goal.sum()}")


if __name__ == "__main__":
    main()
