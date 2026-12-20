"""Wyscout public event data (Pappalardo et al. 2019, CC BY 4.0) -> shots in the StatsBomb schema.

Input:  data/wyscout/events/events_*.json, data/wyscout/matches/matches_*.json,
        data/wyscout/raw/teams.json   (figshare collection 4415000; licence record in
        reports/wyscout_licence_check.json)
Output: data/wyscout/shots.parquet

Coordinates: Wyscout x, y are 0..100 percentages from the attacking team's view
(x towards the opponent goal, y towards the attacker's right), not to scale. We map
them piecewise-linearly between pitch markings, using Wyscout's own published
dimensions (as encoded in kloppy's WyscoutPitchDimensions: penalty spot 10, box
16 x 62, six-yard box 6 x 26, goal 12 wide), onto StatsBomb units. No StatsBomb
data is used to fit the mapping. Check: Wyscout penalties sit at (90, 50) -> (108, 40).

Overlap with StatsBomb open data (to keep the StatsBomb test set clean):
the 2018 World Cup and Barcelona's 2017/18 La Liga matches are in both. They
are flagged `overlaps_statsbomb` and left out of training.

Changes made to the licensed data (CC BY 4.0 asks us to say so): kept only
shot events (open-play shots, direct free kicks, penalties), converted
coordinates, derived assist and context flags from the preceding events, and
dropped player names (only Wyscout ids are kept).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
WY = ROOT / "data" / "wyscout"

# Wyscout % -> StatsBomb units, along the pitch (attacking direction) and across it
X_WY = [0, 6, 10, 16, 50, 84, 90, 94, 100]
X_SB = [0, 6, 12, 18, 60, 102, 108, 114, 120]
Y_WY = [0, 19, 37, 44, 50, 56, 63, 81, 100]
Y_SB = [0, 18, 30, 36, 40, 44, 50, 62, 80]

COMPETITIONS = {"England": "Premier League", "France": "Ligue 1", "Germany": "1. Bundesliga",
                "Italy": "Serie A", "Spain": "La Liga", "European_Championship": "UEFA Euro",
                "World_Cup": "FIFA World Cup"}
SEASONS = {"European_Championship": "2016", "World_Cup": "2018"}
PERIOD = {"1H": 1, "2H": 2, "E1": 3, "E2": 4, "P": 5}
BARCELONA = 676

GOAL, LEFT, RIGHT, HEAD_BODY, COUNTER, THROUGH, ACCURATE = 101, 401, 402, 403, 1901, 901, 1801
SHOT, FREE_KICK_SHOT, PENALTY = 100, 33, 35
CROSS, FREE_KICK_CROSS, CORNER = 80, 32, 30
ASSIST_WINDOW = 10.0          # s between the assisting pass and the shot


def to_statsbomb(x, y):
    return np.interp(x, X_WY, X_SB), np.interp(y, Y_WY, Y_SB)


def find_assist(evs, i):
    """The pass that set up shot evs[i], walking back over the shooter's own touches
    and the opponent's half of duels. None when something else came first."""
    shot = evs[i]
    for j in range(i - 1, -1, -1):
        ev = evs[j]
        if ev["matchPeriod"] != shot["matchPeriod"] or shot["eventSec"] - ev["eventSec"] > ASSIST_WINDOW:
            return None
        same_team = ev["teamId"] == shot["teamId"]
        is_pass = ev["eventId"] == 8 or (ev["eventId"] == 3 and ev["subEventId"] in (CORNER, 31, FREE_KICK_CROSS, 36))
        if same_team and is_pass:
            return ev if ACCURATE in {t["id"] for t in ev["tags"]} else None
        if same_team and ev["playerId"] == shot["playerId"] and ev["eventId"] in (1, 7):
            continue                       # the shooter's own duel / touch / acceleration
        if not same_team and ev["eventId"] == 1:
            continue                       # the opponent's side of a duel
        return None
    return None


def extract(name):
    evs_all = json.loads((WY / "events" / f"events_{name}.json").read_text(encoding="utf-8"))
    matches = json.loads((WY / "matches" / f"matches_{name}.json").read_text(encoding="utf-8"))
    teams_of = {m["wyId"]: {int(t) for t in m["teamsData"]} for m in matches}
    date_of = {m["wyId"]: m["dateutc"][:10] for m in matches}
    by_match = {}
    for ev in evs_all:
        by_match.setdefault(ev["matchId"], []).append(ev)
    del evs_all

    rows = []
    for mid, evs in by_match.items():
        evs.sort(key=lambda e: (PERIOD[e["matchPeriod"]], e["eventSec"]))
        for i, ev in enumerate(evs):
            if not (ev["eventId"] == 10 or (ev["eventId"] == 3 and ev["subEventId"] in (FREE_KICK_SHOT, PENALTY))):
                continue
            tags = {t["id"] for t in ev["tags"]}
            wx, wy = ev["positions"][0]["x"], ev["positions"][0]["y"]
            x, y = to_statsbomb(wx, wy)
            assist = None if ev["subEventId"] == PENALTY else find_assist(evs, i)
            a_tags = {t["id"] for t in assist["tags"]} if assist else set()
            a_sub = assist["subEventId"] if assist else None
            rows.append({
                "shot_id": f"wy{ev['id']}", "match_id": mid, "event_id": ev["id"],
                "competition": COMPETITIONS[name], "season": SEASONS.get(name, "2017/2018"),
                "gender": "male", "match_date": date_of.get(mid),
                "team_id": ev["teamId"], "player_id": ev["playerId"],
                "period": PERIOD[ev["matchPeriod"]], "second_in_period": ev["eventSec"],
                "wy_x": wx, "wy_y": wy, "x": x, "y": y,
                "is_goal": int(GOAL in tags),
                "shot_type": {SHOT: "Open Play", FREE_KICK_SHOT: "Free Kick", PENALTY: "Penalty"}[ev["subEventId"]],
                "body_part": "Head" if HEAD_BODY in tags else "Left Foot" if LEFT in tags
                             else "Right Foot" if RIGHT in tags else None,
                "play_pattern": "From Counter" if COUNTER in tags else "Other",
                "has_assist": assist is not None,
                "assist_type": "Corner" if a_sub == CORNER else None,
                "assist_cross": a_sub in (CROSS, FREE_KICK_CROSS),
                "assist_through_ball": THROUGH in a_tags,
                "overlaps_statsbomb": name == "World_Cup" or (name == "Spain" and BARCELONA in teams_of.get(mid, set())),
            })
    return pd.DataFrame(rows)


def main():
    df = pd.concat([extract(n) for n in COMPETITIONS], ignore_index=True)
    df.to_parquet(WY / "shots.parquet", index=False)
    pk = df[df.shot_type == "Penalty"]
    print(f"{len(df)} shots from {df.match_id.nunique()} matches; penalties {len(pk)} "
          f"(median spot {pk.wy_x.median():.0f},{pk.wy_y.median():.0f} -> {pk.x.median():.1f},{pk.y.median():.1f})")
    npk = df[df.shot_type != "Penalty"]
    print(npk.groupby("competition").agg(matches=("match_id", "nunique"), shots=("shot_id", "size"),
                                         goal_rate=("is_goal", "mean")).round(3).to_string())
    print("\nnon-penalty:", len(npk), "goal rate", round(npk.is_goal.mean(), 4))
    print("overlap with StatsBomb (excluded from training):", int(npk.overlaps_statsbomb.sum()), "shots,",
          npk[npk.overlaps_statsbomb].match_id.nunique(), "matches")
    for c in ["shot_type", "body_part", "play_pattern", "has_assist", "assist_type", "assist_cross", "assist_through_ball"]:
        print(npk[c].value_counts(dropna=False).to_dict())


if __name__ == "__main__":
    main()
