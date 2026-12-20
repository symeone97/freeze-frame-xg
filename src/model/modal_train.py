"""Hyperparameter sweep for v2 on Modal GPUs. Each config runs in its own container.

One-time setup (needs your Modal account):
    .\.venv\Scripts\python.exe -m pip install modal
    .\.venv\Scripts\python.exe -m modal setup

Run from the project root:
    .\.venv\Scripts\python.exe -m modal run src/model/modal_train.py --variant hybrid

Uploads only data/v2_dataset.npz + data/v2_meta.json (about 13 MB of public
StatsBomb-derived data) and the src/ model code. Each container trains one
config on a GPU and returns its best validation log loss. Results are saved to
reports/sweep_<variant>.json, best first. Pick the winner, then train it
locally (or here) with several seeds via train_v2.py.

Not yet run here: written against the current Modal Python API (App,
Image.add_local_*, .starmap). If Modal's API has changed, adjust the image and
decorator lines.
"""
import itertools
import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[2]
REMOTE = "/root/project"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch", "numpy")
    .add_local_file(ROOT / "src" / "model" / "__init__.py", f"{REMOTE}/src/model/__init__.py")
    .add_local_file(ROOT / "src" / "model" / "v2_model.py", f"{REMOTE}/src/model/v2_model.py")
    .add_local_file(ROOT / "src" / "model" / "train_v2.py", f"{REMOTE}/src/model/train_v2.py")
    .add_local_file(ROOT / "data" / "v2_dataset.npz", f"{REMOTE}/data/v2_dataset.npz")
    .add_local_file(ROOT / "data" / "v2_meta.json", f"{REMOTE}/data/v2_meta.json")
)
app = modal.App("xg-v2-sweep", image=image)

GRID = {
    "d": [64, 128],
    "layers": [2, 3, 4],
    "dropout": [0.1, 0.2],
    "lr": [5e-4, 1e-3],
}


@app.function(gpu="T4", timeout=3600)
def run(variant: str, cfg: dict, seed: int = 0) -> dict:
    import sys
    sys.path.insert(0, f"{REMOTE}/src")
    from model import train_v2
    full = {**train_v2.DEFAULT_CFG, **cfg}
    D = train_v2.load(variant, f"{REMOTE}/data/v2_dataset.npz", f"{REMOTE}/data/v2_meta.json")
    _, best = train_v2.train_one(D, seed, full, device="cuda", log=lambda *_: None)
    return {"cfg": full, "seed": seed, "val_log_loss": best}


@app.local_entrypoint()
def main(variant: str = "hybrid"):
    keys = list(GRID)
    cfgs = [dict(zip(keys, vals)) for vals in itertools.product(*GRID.values())]
    print(f"launching {len(cfgs)} configs for variant={variant}")
    results = sorted(run.starmap([(variant, c) for c in cfgs]), key=lambda r: r["val_log_loss"])
    for r in results[:10]:
        print(f"{r['val_log_loss']:.4f}  {r['cfg']}")
    out = ROOT / "reports" / f"sweep_{variant}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"saved {out}")
