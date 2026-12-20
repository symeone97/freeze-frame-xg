"""Extract every PFF FC World Cup 2022 shot with all 22 players' positions AND velocities.

Input (as downloaded from PFF, see README):  data/pff/
  Event Data/<game>.json        shots, outcome, players at the event (latest spec, v2.5)
  Tracking Data/<game>.jsonl.bz2  ~30 fps broadcast tracking (Sportlogiq, PFF-smoothed)
  Metadata/<game>.json          fps, pitch size
Output:
  data/pff_shots.parquet    one row per non-penalty shot
  data/pff_players.parquet  22 rows per shot: position + velocity (m, m/s)

Coordinates are converted to the shooting team attacking towards +x, in
metres with the origin at the pitch centre (PFF convention), goal at x = +52.5.
Velocities come from the Kalman-smoothed tracks: (position at the shot frame -
position VEL_DT seconds earlier) / elapsed time. Only past frames are used, so
nothing from after the shot leaks in.
"""
import bz2
import json
import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PFF = ROOT / "data" / "pff"
VEL_DT = 0.2          # seconds of history used for velocity
WINDOW = 0.6          # seconds of frames kept before each shot
TIME_RE = re.compile(r'"videoTimeMs":\s*([0-9.]+)')


def shots_of(game: str):
    ev = json.loads((PFF / "Event Data" / f"{game}.json").read_text(encoding="utf-8"))
    out = []
    for e in ev:
        p, g = e.get("possessionEvents") or {}, e.get("gameEvents") or {}
        if p.get("possessionEventType") != "SH" or p.get("nonEvent"):
            continue
        players = [dict(q, home=side == "homePlayers") for side in ("homePlayers", "awayPlayers")
                   for q in (e.get(side) or [])]
        ball = (e.get("ball") or [{}])[0]
        out.append({
            "game_id": int(game), "pe_id": int(e["possessionEventId"]), "event_time": float(e["eventTime"]),
            "period": g.get("period"), "game_clock": p.get("gameClock"),
            "team": g.get("teamName"), "home": bool(g.get("homeTeam")),
            "shooter_id": p.get("shooterPlayerId"), "shooter": p.get("shooterPlayerName"),
            "keeper_id": p.get("keeperPlayerId"), "setpiece": g.get("setpieceType"),
            "outcome": p.get("shotOutcomeType"), "is_goal": int(p.get("shotOutcomeType") == "G"),
            "body": p.get("bodyType"), "shot_type": p.get("shotType"), "nature": p.get("shotNatureType"),
            "ball_height_type": p.get("ballHeightType"), "pressure": p.get("pressureType"),
            "body_movement": p.get("bodyMovementType"),
            "attack_dir": (e.get("stadiumMetadata") or {}).get("teamAttackingDirection"),
            "event_ball": (ball.get("x"), ball.get("y"), ball.get("z")),
            "event_players": players,
        })
    return out


def process(game: str):
    shots = shots_of(game)
    if not shots:
        return [], []
    targets = np.array([s["event_time"] for s in shots])
    frames = {}                                     # videoTime(s) -> parsed frame
    with bz2.open(PFF / "Tracking Data" / f"{game}.jsonl.bz2", "rt", encoding="utf-8") as f:
        for line in f:
            m = TIME_RE.search(line, 0, 400)
            if not m:
                continue
            t = float(m.group(1)) / 1000
            d = t - targets
            if ((d >= -WINDOW) & (d <= 0.05)).any():
                frames.setdefault(round(t, 3), []).append(json.loads(line))
    times = np.array(sorted(frames))

    shot_rows, player_rows = [], []
    for s in shots:
        if len(times) == 0:
            break
        # shot frame: the frame tagged with this possession event, else the last frame at/before the event
        tagged = [fr for t in times[(times >= s["event_time"] - WINDOW) & (times <= s["event_time"] + 0.05)]
                  for fr in frames[t] if fr.get("possession_event_id") == s["pe_id"]]
        if tagged:
            f0 = tagged[0]
        else:
            ok = times[times <= s["event_time"] + 0.05]
            if len(ok) == 0:
                continue
            f0 = frames[ok[-1]][0]
        t0 = f0["videoTimeMs"] / 1000
        prev = times[times <= t0 - VEL_DT + 1e-3]
        if len(prev) == 0 or t0 - prev[-1] > VEL_DT + 0.1:
            continue
        f1 = frames[prev[-1]][0]
        dt = t0 - prev[-1]
        sign = -1.0 if s["attack_dir"] == "L" else 1.0

        def tracks(fr):
            d = {}
            for side, home in (("homePlayersSmoothed", True), ("awayPlayersSmoothed", False)):
                for q in fr.get(side) or []:
                    d[(home, str(q["jerseyNum"]))] = (q["x"], q["y"], q.get("visibility"))
            return d
        a, b = tracks(f0), tracks(f1)
        info = {(q["home"], str(q["jerseyNum"])): q for q in s["event_players"]}
        raw_vis = {(home, str(q["jerseyNum"])): q.get("visibility")
                   for side, home in (("homePlayers", True), ("awayPlayers", False)) for q in f0.get(side) or []}
        for key, (x, y, _) in a.items():
            if key not in b:
                continue
            q = info.get(key, {})
            player_rows.append({
                "pe_id": s["pe_id"], "home": key[0], "jersey": key[1],
                "teammate": key[0] == s["home"], "player_id": q.get("playerId"),
                "position": q.get("positionGroupType"), "is_keeper": q.get("positionGroupType") == "GK",
                "is_shooter": q.get("playerId") is not None and q.get("playerId") == s["shooter_id"],
                "x": sign * x, "y": sign * y,
                "vx": sign * (x - b[key][0]) / dt, "vy": sign * (y - b[key][1]) / dt,
                "visible": raw_vis.get(key) == "VISIBLE",
            })
        balls = f0.get("balls") or [{}]
        bs = f0.get("ballsSmoothed") or {}
        row = {k: v for k, v in s.items() if k not in ("event_players", "event_ball")}
        row.update({"frame": f0.get("frameNum"), "frame_tagged": bool(tagged), "vel_dt": dt,
                    "ball_x": sign * bs["x"] if bs.get("x") is not None else None,
                    "ball_y": sign * bs["y"] if bs.get("y") is not None else None,
                    "ball_z": balls[0].get("z") if balls and balls[0] else None,
                    "event_ball_x": sign * s["event_ball"][0] if s["event_ball"][0] is not None else None,
                    "event_ball_y": sign * s["event_ball"][1] if s["event_ball"][1] is not None else None,
                    "event_ball_z": s["event_ball"][2]})
        shot_rows.append(row)
    return shot_rows, player_rows


def main(workers=8):
    games = sorted(p.name.split(".")[0] for p in (PFF / "Tracking Data").glob("*.jsonl.bz2"))
    print(f"{len(games)} games", flush=True)
    shots, players = [], []
    with Pool(workers) as pool:
        for i, (s, p) in enumerate(pool.imap_unordered(process, games), 1):
            shots += s
            players += p
            if i % 8 == 0:
                print(f"  {i}/{len(games)} games, {len(shots)} shots", flush=True)
    S, P = pd.DataFrame(shots), pd.DataFrame(players)
    S.to_parquet(ROOT / "data" / "pff_shots.parquet", index=False)
    P.to_parquet(ROOT / "data" / "pff_players.parquet", index=False)
    print(f"saved {len(S)} shots ({S.is_goal.mean():.3f} goal rate), {len(P)} player rows, "
          f"{S.frame_tagged.mean():.0%} with a tagged shot frame")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
