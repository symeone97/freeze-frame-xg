"""Train the v2 set-transformer xG model.

  python train_v2.py --variant pure   --seeds 0 1 2
  python train_v2.py --variant hybrid --seeds 0 1 2

pure   = player tokens + geometry + context (no hand-made physics features)
hybrid = pure + the v1 freeze-frame physics features as extra global inputs

Early-stops on validation log loss (with left/right flip test-time averaging).
Saves models/v2_<variant>_s<seed>.pt and data/v2_preds_<variant>.npy, which
holds the seed-ensemble P(goal) for every row of data/v2_dataset.npz.
The same train_one() is used by modal_train.py for GPU sweeps.
"""
import sys
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/: so this file also runs on its own
from model.v2_model import SetXG

ROOT = Path(__file__).resolve().parents[2]
DATA, MODELS = ROOT / "data", ROOT / "models"
DEFAULT_CFG = dict(d=64, layers=3, heads=4, dropout=0.1, lr=1e-3, wd=1e-4, batch=512,
                   max_epochs=40, patience=6)


def load(variant, path=DATA / "v2_dataset.npz", meta_path=DATA / "v2_meta.json"):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(Path(meta_path).read_text())
    glob = [z["geo"], z["ctx"]] + ([z["phys"]] if variant == "hybrid" else [])
    swap = list(meta["flip_swap"])
    swap = [i + z["geo"].shape[1] for i in swap]          # positions inside the global vector
    return {"pos": torch.from_numpy(z["pos"]), "role": torch.from_numpy(z["role"].astype(np.int64)),
            "glob": torch.from_numpy(np.concatenate(glob, 1).astype(np.float32)),
            "y": torch.from_numpy(z["y"]), "split": z["split"], "swap": swap}


def flip(pos, glob, swap):
    pos = pos.clone(); pos[..., 1] *= -1
    glob = glob.clone(); glob[:, swap] = glob[:, swap[::-1]]
    return pos, glob


@torch.no_grad()
def predict(model, D, idx, device, batch=4096):
    model.eval()
    out = []
    for i in range(0, len(idx), batch):
        b = idx[i:i + batch]
        pos, role, glob = D["pos"][b].to(device), D["role"][b].to(device), D["glob"][b].to(device)
        p1 = torch.sigmoid(model(pos, role, glob))
        fp, fg = flip(pos, glob, D["swap"])
        p2 = torch.sigmoid(model(fp, role, fg))
        out.append(((p1 + p2) / 2).cpu())
    return torch.cat(out).numpy()


def logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def train_one(D, seed, cfg, device="cpu", log=print):
    torch.manual_seed(seed); np.random.seed(seed)
    tr = np.where(D["split"] == "train")[0]
    va = np.where(D["split"] == "val")[0]
    model = SetXG(D["glob"].shape[1], cfg["d"], cfg["layers"], cfg["heads"], cfg["dropout"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    yv = D["y"][va].numpy()
    best, best_state, bad = np.inf, None, 0
    for ep in range(cfg["max_epochs"]):
        t0 = time.time()
        model.train()
        perm = np.random.permutation(tr)
        tot = 0.0
        for i in range(0, len(perm), cfg["batch"]):
            b = perm[i:i + cfg["batch"]]
            pos, role, glob, y = (D[k][b].to(device) for k in ("pos", "role", "glob", "y"))
            f = torch.rand(len(b), device=device) < 0.5        # random left/right flip
            fp, fg = flip(pos, glob, D["swap"])
            pos = torch.where(f[:, None, None], fp, pos)
            glob = torch.where(f[:, None], fg, glob)
            loss = F.binary_cross_entropy_with_logits(model(pos, role, glob), y)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(b)
        vl = logloss(yv, predict(model, D, va, device))
        sched.step(vl)
        log(f"  seed {seed} ep {ep:2d} train {tot / len(tr):.4f} val {vl:.4f} "
            f"lr {opt.param_groups[0]['lr']:.1e} ({time.time() - t0:.0f}s)")
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return model, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["pure", "hybrid"], required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--threads", type=int, default=8)
    for k, v in DEFAULT_CFG.items():
        ap.add_argument(f"--{k}", type=type(v), default=v)
    a = ap.parse_args()
    cfg = {k: getattr(a, k) for k in DEFAULT_CFG}
    torch.set_num_threads(a.threads)
    MODELS.mkdir(exist_ok=True)
    D = load(a.variant)
    print(f"variant={a.variant} cfg={cfg} n_global={D['glob'].shape[1]}", flush=True)
    all_idx = np.arange(len(D["y"]))
    preds = []
    for s in a.seeds:
        model, best = train_one(D, s, cfg, log=lambda m: print(m, flush=True))
        print(f"seed {s}: best val log loss {best:.4f}", flush=True)
        torch.save({"state": model.state_dict(), "cfg": cfg, "variant": a.variant,
                    "n_global": D["glob"].shape[1]}, MODELS / f"v2_{a.variant}_s{s}.pt")
        preds.append(predict(model, D, all_idx, "cpu"))
    p = np.mean(preds, 0)
    np.save(DATA / f"v2_preds_{a.variant}.npy", p)
    va = D["split"] == "val"
    print(f"ensemble val log loss: {logloss(D['y'][va].numpy(), p[va]):.4f}")


if __name__ == "__main__":
    main()
