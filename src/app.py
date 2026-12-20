"""Public non-commercial research demo: interactive freeze-frame xG what-if server.

Designed for Hugging Face Spaces (Docker SDK, port 7860).
Uses the exact same feature code as training (src/model/features.py), serves
synthetic archetypal football scenarios (no raw StatsBomb rows redistributed),
and excludes all private image/video mode modules.
"""
import json
import mimetypes
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model.features import (  # noqa: E402
    BALL_SPEED,
    BOOLEAN,
    CATEGORICAL,
    YD,
    _frame_chunk,
    _pad_frames,
    context,
    freeze_frame_features,
    geometry,
)
from model.v2_infer import V2Ensemble  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
STATIC = WEB / "static"

MODEL = lgb.Booster(model_file=str(ROOT / "models" / "xg_v1.txt"))
FEATURES = MODEL.feature_name()
V2 = V2Ensemble("hybrid")
MODELS = ("blend", "v1", "v2")

OPTIONS = {
    "body_part": ["Head", "Left Foot", "Other", "Right Foot"],
    "shot_type": ["Corner", "Free Kick", "Kick Off", "Open Play"],
    "technique": ["Backheel", "Diving Header", "Half Volley", "Lob", "Normal", "Overhead Kick", "Volley"],
    "play_pattern": [
        "From Corner", "From Counter", "From Free Kick", "From Goal Kick",
        "From Keeper", "From Kick Off", "From Throw In", "Other", "Regular Play",
    ],
    "assist_type": ["Corner", "Free Kick", "Goal Kick", "Interception", "Kick Off", "Recovery", "Throw-in"],
    "assist_height": ["Ground Pass", "High Pass", "Low Pass"],
    "gender": ["female", "male"],
}

DEFAULT_CTX = {
    "body_part": "Right Foot",
    "shot_type": "Open Play",
    "technique": "Normal",
    "play_pattern": "Regular Play",
    "assist_type": None,
    "assist_height": None,
    "gender": "male",
    **{b: False for b in BOOLEAN},
}

LABELS = {
    "physics_xg": "Physics score (open goal x keeper beaten)",
    "gk_beat_frac": "Keeper can't reach",
    "physics_best_target": "Best open target",
    "angle": "Shooting angle",
    "distance": "Distance",
    "log_distance": "Distance",
    "nearest_def_dist": "Nearest defender",
    "open_goal_frac_all": "Goal not blocked",
    "open_goal_frac_def": "Goal not blocked by defenders",
    "visible_goal_frac": "Visible goal",
    "n_def_in_cone": "Defenders in shot cone",
    "gk_dist_to_goal_line": "Keeper off line",
    "gk_offset_from_line": "Keeper off centre line",
    "gk_dist_to_shooter": "Keeper distance",
    "body_part": "Body part",
    "open_goal": "Open goal flag",
    "one_on_one": "One-on-one flag",
    "play_pattern": "Play pattern",
    "shot_type": "Shot type",
    "lateral_offset": "Distance from centre",
    "dist_to_goal_line": "Depth",
}

# Hand-crafted archetypal football scenarios (synthetic; no raw StatsBomb data)
SCENARIOS = [
    {
        "id": "default_box",
        "name": "Edge-of-box strike (default)",
        "note": "Typical open-play chance from ~14 m, angled left with two central defenders in the lane.",
        "shooter": {"x": 106.0, "y": 34.0},
        "players": [
            {"x": 119.0, "y": 39.5, "teammate": False, "keeper": True},
            {"x": 110.0, "y": 36.5, "teammate": False},
            {"x": 111.0, "y": 42.5, "teammate": False},
            {"x": 104.0, "y": 29.5, "teammate": False},
            {"x": 112.5, "y": 47.0, "teammate": False},
            {"x": 108.0, "y": 47.5, "teammate": True},
            {"x": 102.0, "y": 44.0, "teammate": True},
        ],
        "context": {
            "body_part": "Right Foot", "shot_type": "Open Play", "play_pattern": "Regular Play",
            "technique": "Normal", "has_assist": True, "assist_height": "Ground Pass",
        },
    },
    {
        "id": "one_on_one",
        "name": "Counter-attack 1-on-1 vs rushing keeper",
        "note": "Through ball splits the centre-backs; keeper rushes 6 m off the line to close the angle.",
        "shooter": {"x": 108.5, "y": 41.0},
        "players": [
            {"x": 113.5, "y": 40.3, "teammate": False, "keeper": True},
            {"x": 104.5, "y": 37.5, "teammate": False},
            {"x": 103.0, "y": 45.0, "teammate": False},
            {"x": 101.0, "y": 31.0, "teammate": False},
            {"x": 104.0, "y": 51.0, "teammate": True},
        ],
        "context": {
            "body_part": "Right Foot", "shot_type": "Open Play", "play_pattern": "From Counter",
            "technique": "Normal", "one_on_one": True, "has_assist": True,
            "assist_height": "Ground Pass", "assist_through_ball": True,
        },
    },
    {
        "id": "cutback",
        "name": "Cut-back to the penalty spot",
        "note": "Low cut-back from the byline finds an unmarked runner centrally; keeper caught near the post.",
        "shooter": {"x": 109.0, "y": 40.0},
        "players": [
            {"x": 118.5, "y": 43.2, "teammate": False, "keeper": True},
            {"x": 114.5, "y": 44.5, "teammate": False},
            {"x": 113.0, "y": 36.0, "teammate": False},
            {"x": 110.5, "y": 48.0, "teammate": False},
            {"x": 116.0, "y": 52.0, "teammate": True},
            {"x": 114.0, "y": 34.5, "teammate": True},
        ],
        "context": {
            "body_part": "Left Foot", "shot_type": "Open Play", "play_pattern": "Regular Play",
            "technique": "Normal", "first_time": True, "has_assist": True,
            "assist_height": "Ground Pass", "assist_cut_back": True,
        },
    },
    {
        "id": "crowded_box",
        "name": "Crowded box vs low block",
        "note": "Shot from 16 m facing four defenders inside the shooting cone — drag defenders aside to see the jump.",
        "shooter": {"x": 102.5, "y": 38.5},
        "players": [
            {"x": 118.5, "y": 39.8, "teammate": False, "keeper": True},
            {"x": 106.0, "y": 39.0, "teammate": False},
            {"x": 108.5, "y": 37.8, "teammate": False},
            {"x": 109.0, "y": 40.8, "teammate": False},
            {"x": 112.0, "y": 39.5, "teammate": False},
            {"x": 110.0, "y": 44.0, "teammate": False},
            {"x": 111.0, "y": 33.0, "teammate": False},
            {"x": 111.5, "y": 42.0, "teammate": True},
            {"x": 107.0, "y": 46.5, "teammate": True},
        ],
        "context": {
            "body_part": "Right Foot", "shot_type": "Open Play", "play_pattern": "Regular Play",
            "technique": "Normal", "under_pressure": True, "has_assist": True,
            "assist_height": "Ground Pass",
        },
    },
    {
        "id": "corner_header",
        "name": "Back-post header from a corner",
        "note": "Aerial duel at 7 m off a high corner delivery; defenders guarding near post and line.",
        "shooter": {"x": 113.0, "y": 36.2},
        "players": [
            {"x": 118.8, "y": 40.5, "teammate": False, "keeper": True},
            {"x": 114.2, "y": 37.0, "teammate": False},
            {"x": 115.5, "y": 41.0, "teammate": False},
            {"x": 118.5, "y": 43.8, "teammate": False},
            {"x": 113.5, "y": 43.0, "teammate": False},
            {"x": 114.5, "y": 40.0, "teammate": True},
            {"x": 112.5, "y": 44.5, "teammate": True},
        ],
        "context": {
            "body_part": "Head", "shot_type": "Open Play", "play_pattern": "From Corner",
            "technique": "Normal", "under_pressure": True, "aerial_won": True,
            "has_assist": True, "assist_height": "High Pass", "assist_cross": True,
        },
    },
    {
        "id": "free_kick",
        "name": "Direct free kick (22 m, 4-man wall)",
        "note": "Dead-ball strike over a 4-defender wall placed 9.15 m away; keeper guarding the far post.",
        "shooter": {"x": 96.0, "y": 36.0},
        "players": [
            {"x": 119.0, "y": 42.0, "teammate": False, "keeper": True},
            {"x": 106.0, "y": 36.7, "teammate": False},
            {"x": 106.0, "y": 37.5, "teammate": False},
            {"x": 106.0, "y": 38.3, "teammate": False},
            {"x": 106.0, "y": 39.1, "teammate": False},
            {"x": 110.0, "y": 46.0, "teammate": False},
            {"x": 109.0, "y": 44.5, "teammate": True},
        ],
        "context": {
            "body_part": "Right Foot", "shot_type": "Free Kick", "play_pattern": "From Free Kick",
            "technique": "Normal", "has_assist": False,
        },
    },
]


def _clean(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    if isinstance(v, (np.integer, np.bool_)):
        return v.item()
    if isinstance(v, np.floating):
        return None if np.isnan(v) else float(v)
    return v


def _clamp_players(players):
    out = []
    for p in (players or [])[:22]:
        x = float(np.clip(float(p["x"]), 0.0, 120.0))
        y = float(np.clip(float(p["y"]), 0.0, 80.0))
        out.append({"x": x, "y": y, "teammate": bool(p.get("teammate")), "keeper": bool(p.get("keeper"))})
    return out


def build_X(shooters, players, ctx):
    c = {**DEFAULT_CTX, **(ctx or {})}
    n = len(shooters)
    shots = pd.DataFrame({
        "shot_id": np.arange(n),
        "x": [float(np.clip(s[0], 0.0, 120.0)) for s in shooters],
        "y": [float(np.clip(s[1], 0.0, 80.0)) for s in shooters],
    })
    for k in CATEGORICAL:
        shots[k] = pd.Series([c[k]] * n, dtype=object)
    for k in BOOLEAN:
        shots[k] = bool(c[k])
    ff = pd.DataFrame(
        [
            {"shot_id": i, "x": p["x"], "y": p["y"], "teammate": p["teammate"],
             "is_keeper": p["keeper"], "position": None}
            for i in range(n) for p in players
        ],
        columns=["shot_id", "x", "y", "teammate", "is_keeper", "position"],
    )
    X = pd.concat([geometry(shots), context(shots), freeze_frame_features(shots, ff)], axis=1)
    return X[FEATURES], shots, ff


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def predict_all(X, shots, ff):
    v1 = MODEL.predict(X)
    v2 = V2.predict(shots, ff)
    blend = 1 / (1 + np.exp(-(_logit(v1) + _logit(v2)) / 2))
    return {"blend": blend, "v1": v1, "v2": v2}


def predict(body):
    s = body["shooter"]
    sx, sy = float(np.clip(float(s["x"]), 0.0, 120.0)), float(np.clip(float(s["y"]), 0.0, 80.0))
    players = _clamp_players(body.get("players", []))
    ctx = body.get("context", {})
    X, shots, ff = build_X([(sx, sy)], players, ctx)
    allp = {k: float(v[0]) for k, v in predict_all(X, shots, ff).items()}
    chosen = body.get("model", "blend") if body.get("model") in MODELS else "blend"
    p = allp[chosen]
    contrib = MODEL.predict(X, pred_contrib=True)[0]
    why = sorted(zip(FEATURES, contrib[:-1]), key=lambda t: -abs(t[1]))[:7]

    pos, mask, mate, keeper, _ = _pad_frames(shots, ff)
    S = np.array([[sx * YD, sy * YD]])
    head = (ctx or {}).get("body_part") == "Head"
    _, det = _frame_chunk(
        S, pos, mask, mate, keeper,
        np.array([BALL_SPEED["head" if head else "foot"]]), detail=True,
    )
    row = X.iloc[0]
    return {
        "p_goal": p,
        "model": chosen,
        "models": allp,
        "features": {
            k: _clean(row[k]) for k in [
                "distance", "angle", "physics_xg", "open_goal_frac_all",
                "gk_beat_frac", "n_def_in_cone", "nearest_def_dist", "gk_dist_to_goal_line",
            ]
        },
        "why": [
            {"feature": f, "label": LABELS.get(f, f.replace("_", " ")),
             "value": _clean(row[f]), "logodds": float(v)}
            for f, v in why
        ],
        "targets": [
            {"y": float(y), "p_clear": float(a), "p_save": float(b), "p_goal": float(g)}
            for y, a, b, g in zip(det["target_y"], det["p_clear"][0], det["p_save"][0], det["p_goal"][0])
        ],
    }


def heatmap(body):
    xs = np.arange(84.0, 119.6, 1.5)
    ys = np.arange(6.5, 73.6, 1.5)
    grid = [(x, y) for x in xs for y in ys]
    players = _clamp_players(body.get("players", []))
    X, shots, ff = build_X(grid, players, body.get("context", {}))
    chosen = body.get("model", "blend") if body.get("model") in MODELS else "blend"
    p = MODEL.predict(X) if chosen == "v1" else predict_all(X, shots, ff)[chosen]
    return {"xs": xs.tolist(), "ys": ys.tolist(), "p": p.reshape(len(xs), len(ys)).round(4).tolist()}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            return self._send(200, (WEB / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/healthz":
            return self._send(200, json.dumps({"ok": True}))
        if path == "/api/options":
            return self._send(200, json.dumps(OPTIONS))
        if path == "/api/scenarios":
            return self._send(200, json.dumps(SCENARIOS))
        if path.startswith("/static/"):
            rel = path[len("/static/"):]
            if "/" not in rel and "\\" not in rel and not rel.startswith("."):
                fp = STATIC / rel
                if fp.is_file():
                    ctype, _ = mimetypes.guess_type(str(fp))
                    return self._send(200, fp.read_bytes(), ctype or "application/octet-stream")
        self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n <= 0 or n > 65536:
                return self._send(400, json.dumps({"error": "invalid body size"}))
            body = json.loads(self.rfile.read(n))
            if path == "/api/predict":
                return self._send(200, json.dumps(predict(body)))
            if path == "/api/heatmap":
                return self._send(200, json.dumps(heatmap(body)))
            self._send(404, json.dumps({"error": "not found"}))
        except Exception as exc:
            self._send(400, json.dumps({"error": str(exc)}))


def main():
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(sys.argv[1]) if len(sys.argv) > 1 else int(os.environ.get("PORT", "7860"))
    server = ThreadingHTTPServer((host, port), Handler)
    print(f"Freeze-frame xG public demo listening on http://{host}:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
