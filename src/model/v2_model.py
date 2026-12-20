"""v2 model: a set transformer over player tokens (permutation-invariant).

Each token is a player. The shooter is token 0, and its output is the readout.
Token features are computed from raw positions inside the model, so flip
augmentation is just Y -> -Y (plus swapping left/right foot in the context).

Per-token geometric primitives (no hand-tuned physics constants):
  goal-centred X, Y; offset from the shooter; distance to shooter and goal;
  position in the shooter->goal frame (along, across); projection onto and
  distance from the two shot lines (shooter->near post, shooter->far post).
"""
import math

import torch
import torch.nn as nn

POST = 3.66   # half goal width in metres
N_ROLES = 5
TOKEN_FEATS = 14


def token_features(pos: torch.Tensor) -> torch.Tensor:
    """pos: (B, T, 2) goal-centred metres, token 0 = shooter -> (B, T, TOKEN_FEATS)."""
    s = pos[:, :1, :]                                    # shooter (B,1,2)
    rel = pos - s
    d_shooter = rel.norm(dim=-1, keepdim=True)
    d_goal = pos.norm(dim=-1, keepdim=True)
    to_goal = -s                                         # goal centre is the origin
    L = to_goal.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    e = to_goal / L
    along = (rel * e).sum(-1, keepdim=True) / L          # 0 at shooter, 1 at goal line centre
    across = rel[..., :1] * e[..., 1:] - rel[..., 1:] * e[..., :1]
    feats = [pos[..., :1] / 20, pos[..., 1:] / 20, rel / 10, d_shooter / 10, d_goal / 20,
             along, across / 5]
    for py in (-POST, POST):                             # the two shot lines to the posts
        post = torch.tensor([0.0, py], device=pos.device)
        D = post - s
        L2 = (D ** 2).sum(-1, keepdim=True).clamp_min(1e-3)
        u = (rel * D).sum(-1, keepdim=True) / L2
        closest = u.clamp(0, 1) * D
        dist = (rel - closest).norm(dim=-1, keepdim=True)
        feats += [u.clamp(-1, 2), dist / 5, torch.exp(-dist / 1.0)]
    return torch.cat(feats, -1)


class SetXG(nn.Module):
    def __init__(self, n_global: int, d: int = 64, layers: int = 3, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.tok = nn.Sequential(nn.Linear(TOKEN_FEATS, d), nn.GELU(), nn.Linear(d, d))
        self.role = nn.Embedding(N_ROLES, d)
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.glob = nn.Sequential(nn.Linear(n_global, d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.pool_q = nn.Parameter(torch.randn(1, 1, d) / math.sqrt(d))
        self.pool = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.head = nn.Sequential(nn.LayerNorm(3 * d), nn.Linear(3 * d, d), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(d, 1))

    def forward(self, pos, role, glob):
        g = self.glob(glob)
        x = self.tok(token_features(pos)) + self.role(role.clamp_min(0).long())
        x = torch.cat([x, g[:, None, :]], 1)              # context as one extra token
        pad = torch.cat([role < 0, torch.zeros_like(role[:, :1], dtype=torch.bool)], 1)
        h = self.enc(x, src_key_padding_mask=pad)
        shooter = h[:, 0]
        pooled, _ = self.pool(self.pool_q.expand(len(h), -1, -1), h, h, key_padding_mask=pad)
        return self.head(torch.cat([shooter, pooled[:, 0], g], -1)).squeeze(-1)
