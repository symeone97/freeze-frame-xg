"""Download every shot (with its freeze frame) from StatsBomb open data.

Output:
  data/shots.parquet          one row per shot
  data/freeze_frames.parquet  one row per player visible in a shot's freeze frame
  data/cache/<match_id>.json  per-match shot extract, so reruns are resumable

StatsBomb coordinates: pitch is 120 x 80 (yards), the shooting team always
attacks towards x = 120, goal posts at y = 36 and y = 44.

Data licence: StatsBomb open data is free for non-commercial use with
attribution (https://github.com/statsbomb/open-data).
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
CACHE = DATA / "cache"

session = requests.Session()


def get_json(url: str, tries: int = 6):
    for i in range(tries):
        try:
            r = session.get(url, timeout=120)
            if r.status_code == 200:
                return r.json()
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 ** i)
    raise RuntimeError(f"failed: {url}")


def extract_shots(match: dict, comp: dict) -> list[dict]:
    events = get_json(f"{BASE}/events/{match['match_id']}.json") or []
    by_id = {e["id"]: e for e in events}
    shots = []
    for e in events:
        if e["type"]["name"] != "Shot":
            continue
        s = e["shot"]
        kp = by_id.get(s.get("key_pass_id")) if s.get("key_pass_id") else None
        p = (kp or {}).get("pass", {})
        shots.append({
            "shot_id": e["id"],
            "match_id": match["match_id"],
            "competition": comp["competition_name"],
            "season": comp["season_name"],
            "gender": comp["competition_gender"],
            "match_date": match.get("match_date"),
            "period": e["period"],
            "minute": e["minute"],
            "second": e["second"],
            "team": e["team"]["name"],
            "player": e.get("player", {}).get("name"),
            "position": e.get("position", {}).get("name"),
            "x": e["location"][0],
            "y": e["location"][1],
            "end_x": s["end_location"][0],
            "end_y": s["end_location"][1],
            "end_z": s["end_location"][2] if len(s["end_location"]) > 2 else None,
            "outcome": s["outcome"]["name"],
            "is_goal": int(s["outcome"]["name"] == "Goal"),
            "shot_type": s["type"]["name"],            # Open Play / Penalty / Free Kick / Corner / Kick Off
            "body_part": s["body_part"]["name"],
            "technique": s["technique"]["name"],
            "play_pattern": e["play_pattern"]["name"],
            "first_time": bool(s.get("first_time", False)),
            "one_on_one": bool(s.get("one_on_one", False)),
            "open_goal": bool(s.get("open_goal", False)),
            "follows_dribble": bool(s.get("follows_dribble", False)),
            "aerial_won": bool(s.get("aerial_won", False)),
            "deflected": bool(s.get("deflected", False)),
            "under_pressure": bool(e.get("under_pressure", False)),
            "assist_type": p.get("type", {}).get("name") if kp else None,
            "assist_height": p.get("height", {}).get("name") if kp else None,
            "assist_cross": bool(p.get("cross", False)),
            "assist_through_ball": bool(p.get("through_ball", False) or p.get("technique", {}).get("name") == "Through Ball"),
            "assist_cut_back": bool(p.get("cut_back", False)),
            "has_assist": kp is not None,
            "statsbomb_xg": s.get("statsbomb_xg"),
            "freeze_frame": s.get("freeze_frame"),
        })
    return shots


def process(match: dict, comp: dict) -> list[dict]:
    f = CACHE / f"{match['match_id']}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    shots = extract_shots(match, comp)
    f.write_text(json.dumps(shots), encoding="utf-8")
    return shots


def main(workers: int = 8):
    CACHE.mkdir(parents=True, exist_ok=True)
    comps = get_json(f"{BASE}/competitions.json")
    jobs = []
    for c in comps:
        matches = get_json(f"{BASE}/matches/{c['competition_id']}/{c['season_id']}.json") or []
        jobs += [(m, c) for m in matches]
    print(f"{len(comps)} competition-seasons, {len(jobs)} matches", flush=True)

    rows, done = [], 0
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(process, m, c) for m, c in jobs]
        for fu in as_completed(futs):
            rows += fu.result()
            done += 1
            if done % 200 == 0:
                print(f"  {done}/{len(jobs)} matches, {len(rows)} shots", flush=True)

    ff_rows = []
    for r in rows:
        for p in r.pop("freeze_frame") or []:
            ff_rows.append({
                "shot_id": r["shot_id"],
                "x": p["location"][0],
                "y": p["location"][1],
                "teammate": bool(p["teammate"]),
                "position": p.get("position", {}).get("name"),
                "is_keeper": p.get("position", {}).get("name") == "Goalkeeper",
            })

    shots = pd.DataFrame(rows).drop_duplicates("shot_id")
    ff = pd.DataFrame(ff_rows)
    shots.to_parquet(DATA / "shots.parquet", index=False)
    ff.to_parquet(DATA / "freeze_frames.parquet", index=False)
    print(f"saved {len(shots)} shots ({shots.is_goal.mean():.3f} goal rate), "
          f"{len(ff)} freeze-frame rows")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 8)
