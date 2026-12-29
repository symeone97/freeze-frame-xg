"""Shot features: geometry, freeze-frame "physics prior" features, and context.

StatsBomb units are yards (posts at y=36/44 are 8 units apart = 7.32 m goal),
so we convert with 0.9144 m per unit on both axes. All features are in metres
and seconds.

Physics prior (see docs/literature-review.md, section 4):
  We spread K target points across the goal mouth. For each target the ball
  travels in a straight line at a constant speed. Each outfield player (both
  teams) can block the ray if the ray passes within their reach, where reach
  grows a little with the time they get to react. The keeper saves if they can
  get to the closest point of the ray before the ball passes it (reaction
  time, then movement at a fixed speed, plus arm reach). Both are made soft with
  a logistic, as in Spearman's pitch-control models. physics_xg is the average,
  over targets, of P(not blocked) * P(keeper doesn't reach it).
"""
import numpy as np
import pandas as pd

YD = 0.9144
GOAL_X = 120.0 * YD
POST_L, POST_R = 36.0 * YD, 44.0 * YD
GOAL_Y = 40.0 * YD

# physics constants (deliberately simple, literature-typical values).
# v1/v2 were trained with these defaults; fit_physics.py can fit them to data,
# and any call can pass its own dict (missing keys fall back to the defaults).
K_TARGETS = 21          # aim points across the goal mouth
TARGET_INSET = 0.25     # m inside each post
DEFAULT_PHYS = {
    "ball_speed_foot": 25.0, "ball_speed_head": 14.0,          # m/s
    "gk_react": 0.20, "gk_speed": 4.5, "gk_reach": 1.0,         # s, m/s, m
    "def_radius": 0.40, "def_react": 0.25, "def_speed": 3.0, "def_max_extra": 1.0,
    "sigma_t": 0.10, "sigma_d": 0.15,                           # softness (s, m)
    "aim_corner": 0.0,      # >0: shooters aim more towards the posts (target weights)
}
BALL_SPEED = {"foot": DEFAULT_PHYS["ball_speed_foot"], "head": DEFAULT_PHYS["ball_speed_head"]}

MAX_PLAYERS = 22


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def geometry(df: pd.DataFrame) -> pd.DataFrame:
    sx, sy = df.x * YD, df.y * YD
    dx, dy = GOAL_X - sx, GOAL_Y - sy
    out = pd.DataFrame(index=df.index)
    out["distance"] = np.hypot(dx, dy)
    a1 = np.arctan2(POST_L - sy, dx)
    a2 = np.arctan2(POST_R - sy, dx)
    out["angle"] = np.abs(a2 - a1)
    out["log_distance"] = np.log(out.distance.clip(lower=0.5))
    out["dist_to_goal_line"] = dx
    out["lateral_offset"] = np.abs(dy)
    return out


def _pad_frames(shots: pd.DataFrame, ff: pd.DataFrame):
    """Freeze frames -> padded arrays aligned with `shots` rows."""
    idx = pd.Series(np.arange(len(shots)), index=shots.shot_id.values)
    ff = ff[ff.shot_id.isin(idx.index)].copy()
    ff["row"] = idx.loc[ff.shot_id].values
    ff["slot"] = ff.groupby("row").cumcount()
    ff = ff[ff.slot < MAX_PLAYERS]
    n = len(shots)
    pos = np.zeros((n, MAX_PLAYERS, 2))
    mask = np.zeros((n, MAX_PLAYERS), bool)
    mate = np.zeros((n, MAX_PLAYERS), bool)
    keeper = np.zeros((n, MAX_PLAYERS), bool)
    r, s = ff.row.values, ff.slot.values
    pos[r, s, 0], pos[r, s, 1] = ff.x.values * YD, ff.y.values * YD
    mask[r, s] = True
    mate[r, s] = ff.teammate.values
    keeper[r, s] = ff.is_keeper.values
    has_frame = np.zeros(n, bool)
    has_frame[np.unique(r)] = True
    return pos, mask, mate, keeper, has_frame


def _in_triangle(p, a, b, c):
    """p: (n,M,2); a,b,c: (n,2) or (2,). Point-in-triangle by sign of cross products."""
    def cross(o, u, v):
        return (u[..., 0] - o[..., 0]) * (v[..., 1] - o[..., 1]) - (u[..., 1] - o[..., 1]) * (v[..., 0] - o[..., 0])
    a, b, c = (np.broadcast_to(np.asarray(t)[..., None, :] if np.ndim(t) == 2 else t, p.shape) for t in (a, b, c))
    d1, d2, d3 = cross(a, b, p), cross(b, c, p), cross(c, a, p)
    neg = (d1 < 0) | (d2 < 0) | (d3 < 0)
    pos = (d1 > 0) | (d2 > 0) | (d3 > 0)
    return ~(neg & pos)


def _frame_chunk(S, pos, mask, mate, keeper, ball_speed, detail=False, phys=None):
    P = {**DEFAULT_PHYS, **(phys or {})}
    n = len(S)
    opp = mask & ~mate
    gk = opp & keeper
    outfield = mask & ~keeper              # blockers: outfield players of both teams
    out = {}

    # --- simple counts / distances ------------------------------------------
    d_shooter = np.linalg.norm(pos - S[:, None, :], axis=2)
    d_opp = np.where(opp & ~keeper, d_shooter, np.inf)
    out["nearest_def_dist"] = d_opp.min(1)
    for r in (1, 2, 3, 5):
        out[f"n_def_within_{r}m"] = (d_opp < r).sum(1)
    tri = _in_triangle(pos, S, np.array([GOAL_X, POST_L]), np.array([GOAL_X, POST_R]))
    out["n_def_in_cone"] = (tri & opp & ~keeper).sum(1)
    out["n_mates_in_cone"] = (tri & mate).sum(1)
    d_mate = np.where(mate, d_shooter, np.inf)
    out["nearest_mate_dist"] = d_mate.min(1)

    # --- keeper position -----------------------------------------------------
    has_gk = gk.any(1)
    gk_i = gk.argmax(1)
    G = pos[np.arange(n), gk_i]                                  # (n,2), junk if no gk
    to_goal = np.stack([GOAL_X - S[:, 0], GOAL_Y - S[:, 1]], 1)
    to_goal_u = to_goal / np.linalg.norm(to_goal, axis=1, keepdims=True).clip(1e-6)
    rel = G - S
    gk_perp = np.abs(rel[:, 0] * to_goal_u[:, 1] - rel[:, 1] * to_goal_u[:, 0])
    out["has_keeper"] = has_gk
    out["gk_dist_to_goal_line"] = np.where(has_gk, GOAL_X - G[:, 0], np.nan)
    out["gk_dist_to_shooter"] = np.where(has_gk, np.linalg.norm(rel, axis=1), np.nan)
    out["gk_offset_from_line"] = np.where(has_gk, gk_perp, np.nan)
    out["gk_in_cone"] = np.where(has_gk, tri[np.arange(n), gk_i], False)

    # --- ray physics -----------------------------------------------------------
    ty = np.linspace(POST_L + TARGET_INSET, POST_R - TARGET_INSET, K_TARGETS)
    T = np.stack([np.full(K_TARGETS, GOAL_X), ty], 1)            # (K,2)
    D = T[None, :, :] - S[:, None, :]                            # (n,K,2) shot ray
    L2 = (D ** 2).sum(2).clip(1e-6)                              # (n,K)
    L = np.sqrt(L2)
    R = pos[:, None, :, :] - S[:, None, None, :]                 # (n,1,M,2)
    u = (R * D[:, :, None, :]).sum(3) / L2[:, :, None]           # (n,K,M)
    uc = u.clip(0, 1)
    closest = uc[..., None] * D[:, :, None, :]
    dist = np.linalg.norm(R - closest, axis=3)                   # (n,K,M)
    t_ball = uc * L[:, :, None] / ball_speed[:, None, None]      # time for ball to get there

    # blockers: between shooter and goal (u in (0,1)), reach grows with time
    reach = P["def_radius"] + np.minimum(P["def_max_extra"],
                                         P["def_speed"] * np.clip(t_ball - P["def_react"], 0, None))
    p_block = _sigmoid((reach - dist) / P["sigma_d"]) * ((u > 0) & (u < 1))
    p_block_def = np.where((opp & ~keeper)[:, None, :], p_block, 0)
    p_block_all = np.where(outfield[:, None, :], p_block, 0)
    p_clear_def = np.prod(1 - p_block_def, axis=2)               # (n,K)
    p_clear_all = np.prod(1 - p_block_all, axis=2)

    # keeper: reach the closest point of the ray before the ball does
    d_gk = dist[np.arange(n), :, gk_i]                           # (n,K)
    tb_gk = t_ball[np.arange(n), :, gk_i]
    u_gk = u[np.arange(n), :, gk_i]
    # if keeper is behind the shooter or past the line, use time to the target itself
    tb_gk = np.where(u_gk >= 1, L / ball_speed[:, None], tb_gk)
    t_gk = P["gk_react"] + np.clip(d_gk - P["gk_reach"], 0, None) / P["gk_speed"]
    p_save = _sigmoid((tb_gk - t_gk) / P["sigma_t"])
    p_save = np.where(has_gk[:, None], p_save, 0.0)

    # aim distribution over targets: uniform when aim_corner = 0
    off = np.abs(ty - GOAL_Y) / (GOAL_Y - POST_L)                 # 0 centre .. ~1 post
    w = np.exp(P["aim_corner"] * off)
    w = w / w.sum()

    p_goal_k = p_clear_all * (1 - p_save)
    out["open_goal_frac_def"] = p_clear_def @ w
    out["open_goal_frac_all"] = p_clear_all @ w
    out["gk_beat_frac"] = (1 - p_save) @ w
    out["physics_xg"] = p_goal_k @ w
    out["physics_best_target"] = p_goal_k.max(1)
    out["visible_goal_frac"] = (np.where(outfield[:, None, :] | gk[:, None, :],
                                         (dist < P["def_radius"]) & (u > 0) & (u < 1), False).sum(2) == 0) @ w
    if detail:
        return out, {"target_y": ty / YD, "p_clear": p_clear_all, "p_save": p_save, "p_goal": p_goal_k}
    return out


def ball_speeds(body_part, phys=None):
    P = {**DEFAULT_PHYS, **(phys or {})}
    return np.where(np.asarray(body_part) == "Head", P["ball_speed_head"], P["ball_speed_foot"])


def freeze_frame_features(shots: pd.DataFrame, ff: pd.DataFrame, chunk: int = 5000,
                          phys: dict | None = None) -> pd.DataFrame:
    pos, mask, mate, keeper, has_frame = _pad_frames(shots, ff)
    S = np.stack([shots.x.values * YD, shots.y.values * YD], 1)
    speed = ball_speeds(shots.body_part.values, phys)
    parts = []
    for i in range(0, len(shots), chunk):
        sl = slice(i, i + chunk)
        parts.append(pd.DataFrame(_frame_chunk(S[sl], pos[sl], mask[sl], mate[sl], keeper[sl], speed[sl],
                                               phys=phys)))
    out = pd.concat(parts, ignore_index=True).astype(float).replace([np.inf, -np.inf], np.nan)
    out.index = shots.index
    out["n_players_in_frame"] = mask.sum(1).astype(float)
    out.loc[~has_frame, :] = np.nan
    return out


# Shot types no model is trained or scored on (one rule for every script).
#   Penalty  its own situation, constant conversion rate.
#   Corner   a shot taken straight from a corner kick. StatsBomb logs one almost only when it
#            goes in or the keeper has to touch it (33 shots, 18 goals); the thousands of corners
#            that cross the area are passes. So the label says "this was on target": knowledge from
#            after the shot, worth ~45% P(goal) from the corner flag. Reported in reports/corner_effect.json.
EXCLUDED_SHOT_TYPES = ("Penalty", "Corner")


def modelled(shots: pd.DataFrame) -> pd.Series:
    """Rows the xG models cover (see EXCLUDED_SHOT_TYPES)."""
    return ~shots.shot_type.isin(EXCLUDED_SHOT_TYPES)


CATEGORICAL = ["body_part", "shot_type", "technique", "play_pattern", "assist_type", "assist_height", "gender"]
BOOLEAN = ["first_time", "one_on_one", "open_goal", "follows_dribble", "aerial_won", "under_pressure",
           "has_assist", "assist_cross", "assist_through_ball", "assist_cut_back"]
# deliberately excluded (known only after the shot): outcome, end_x/y/z, deflected


def context(df: pd.DataFrame) -> pd.DataFrame:
    out = df[CATEGORICAL].astype("category")
    for c in BOOLEAN:
        out[c] = df[c].astype(int)
    return out


# Context that every provider records the same way, so a model trained on one
# provider (Wyscout public data) can be scored on another (StatsBomb). Inputs use
# the StatsBomb shot schema; wyscout_extract.py writes Wyscout shots in it.
PORTABLE_LOC = ["is_head", "is_free_kick"]
PORTABLE_CTX = PORTABLE_LOC + ["from_counter", "assist_cross", "assist_corner", "assist_through_ball"]


def portable_context(df: pd.DataFrame, cols=PORTABLE_CTX) -> pd.DataFrame:
    """is_head: head or other body part (Wyscout tags only 'head/body').
    from_counter: StatsBomb play pattern 'From Counter' / Wyscout counter-attack tag.
    assist_corner: the assisting pass was a corner (StatsBomb assist_type, Wyscout sub-event)."""
    out = pd.DataFrame(index=df.index)
    out["is_head"] = df.body_part.isin(["Head", "Other"]).astype(int)
    out["is_free_kick"] = (df.shot_type == "Free Kick").astype(int)
    out["from_counter"] = (df.play_pattern == "From Counter").astype(int)
    out["assist_cross"] = df.assist_cross.fillna(False).astype(int)
    out["assist_corner"] = (df.assist_type == "Corner").astype(int)
    out["assist_through_ball"] = df.assist_through_ball.fillna(False).astype(int)
    return out[list(cols)]
