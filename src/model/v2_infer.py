"""Run the trained v2 seed ensemble on arbitrary shots (used by the app).

Rebuilds exactly the inputs v2_data.py made for training: tokens, standardised
geometry/physics with the saved train statistics, one-hot context with the
saved columns. Applies the same left/right flip test-time averaging as
train_v2.predict.
"""
import sys
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: so this file also runs on its own
from model.features import freeze_frame_features, geometry
from model.v2_data import build_tokens, context_onehot, standardise
from model.v2_model import SetXG

ROOT = Path(__file__).resolve().parents[2]


class V2Ensemble:
    def __init__(self, variant="hybrid"):
        self.variant = variant
        self.meta = json.loads((ROOT / "data" / "v2_meta.json").read_text())
        self.models = []
        for f in sorted((ROOT / "models").glob(f"v2_{variant}_s*.pt")):
            ck = torch.load(f, map_location="cpu")
            c = ck["cfg"]
            m = SetXG(ck["n_global"], c["d"], c["layers"], c["heads"], c["dropout"])
            m.load_state_dict(ck["state"])
            m.eval()
            self.models.append(m)
        if not self.models:
            raise FileNotFoundError(f"no models/v2_{variant}_s*.pt; run train_v2.py first")
        n_geo = len(self.meta["geo_cols"])
        self.swap = [i + n_geo for i in self.meta["flip_swap"]]

    def inputs(self, shots: pd.DataFrame, ff: pd.DataFrame):
        pos, role = build_tokens(shots, ff)
        geo, _ = standardise(geometry(shots), {k: tuple(v) for k, v in self.meta["geo_stats"].items()})
        parts = [geo[self.meta["geo_cols"]], context_onehot(shots, self.meta["ctx_cols"])]
        if self.variant == "hybrid":
            phys, _ = standardise(freeze_frame_features(shots, ff),
                                  {k: tuple(v) for k, v in self.meta["phys_stats"].items()})
            parts.append(phys[self.meta["phys_cols"]])
        glob = np.concatenate([p.values for p in parts], 1).astype(np.float32)
        return torch.from_numpy(pos), torch.from_numpy(role.astype(np.int64)), torch.from_numpy(glob)

    @torch.no_grad()
    def predict(self, shots: pd.DataFrame, ff: pd.DataFrame) -> np.ndarray:
        pos, role, glob = self.inputs(shots, ff)
        fpos = pos.clone(); fpos[..., 1] *= -1
        fglob = glob.clone(); fglob[:, self.swap] = glob[:, self.swap[::-1]]
        ps = [(torch.sigmoid(m(pos, role, glob)) + torch.sigmoid(m(fpos, role, fglob))) / 2
              for m in self.models]
        return torch.stack(ps).mean(0).numpy()
