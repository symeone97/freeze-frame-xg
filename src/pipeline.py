"""Rebuild everything with one command.

    python src/pipeline.py              run every stage whose output is missing
    python src/pipeline.py --list       show the stages, their outputs and status
    python src/pipeline.py --only v1 eval_v2      run just these (in pipeline order)
    python src/pipeline.py --from v2_data         run this stage and everything after it
    python src/pipeline.py --force ...  rerun even if the outputs already exist

A stage is skipped when all its outputs exist (unless --force), so a rerun
picks up where it stopped. Each stage's console output is also written to
logs/<stage>.log. Optional stages run only when named with --only/--from:
  v1b   fits the physics constants to data, then retrains v1 with them
  pff*  need the PFF World Cup 2022 download in data/pff/ (see README)

Rough CPU times (8-core laptop): fetch 15-30 min (network), v1 1-2 min,
v2_pure / v2_hybrid about 1 h each, pff_extract 3 min, everything else < 2 min.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC, LOGS = ROOT / "src", ROOT / "logs"

# name, script + args, outputs (relative to ROOT), default?, description
STAGES = [
    ("fetch", ["sources/fetch_statsbomb.py"], ["data/shots.parquet", "data/freeze_frames.parquet"], True,
     "download StatsBomb open-data shots + freeze frames"),
    ("split", ["model/split.py"], ["data/.split_done"], True, "match-level train/val/test split"),
    ("baseline", ["model/baseline.py"], ["reports/baseline_metrics.json"], True, "distance + angle logistic baseline"),
    ("v1", ["model/train_v1.py"], ["models/xg_v1.txt", "reports/v1_metrics.json"], True,
     "LightGBM + physics features"),
    ("v1b", ["model/fit_physics.py", "&&", "model/train_v1.py", "../models/physics_params.json"],
     ["models/xg_v1b.txt", "reports/v1b_metrics.json"], False, "fit physics constants, retrain v1 (optional)"),
    ("v2_data", ["model/v2_data.py"], ["data/v2_dataset.npz", "data/v2_meta.json"], True, "player-token dataset"),
    ("v2_pure", ["model/train_v2.py", "--variant", "pure"], ["data/v2_preds_pure.npy"], True,
     "set transformer, positions only (3 seeds, ~1 h)"),
    ("v2_hybrid", ["model/train_v2.py", "--variant", "hybrid"], ["data/v2_preds_hybrid.npy"], True,
     "set transformer + physics features (3 seeds, ~1 h)"),
    ("eval_v2", ["model/eval_v2.py"], ["reports/v2_metrics.json", "reports/v2_calibration.png"], True,
     "compare v1, v2, blend, StatsBomb xG"),
    ("robustness", ["model/robustness.py"], ["reports/robustness.json", "reports/robustness.md"], True,
     "grouped 5-fold CV of v1 + subgroup breakdown vs StatsBomb (~5 min)"),
    ("robustness_v2", ["model/robustness_v2.py"], ["reports/robustness_v2.json"], False,
     "the same 5 folds for v2 and the blend (15 networks: several hours on CPU; finished parts are kept)"),
    ("players", ["model/players.py"], ["reports/players.csv", "reports/players.md"], True,
     "xG per player: goals vs xG, shrunk finishing skill, repeatability"),
    ("pff_extract", ["sources/pff_extract.py"], ["data/pff_shots.parquet", "data/pff_players.parquet"], False,
     "PFF WC2022 shots + velocities (needs data/pff/)"),
    ("pff_match", ["sources/pff_match.py"], ["data/pff_sb_match.parquet"], False, "match PFF shots to StatsBomb"),
    ("pff_dataset", ["sources/pff_dataset.py"], ["data/pff_frames.parquet", "data/pff_set.parquet"], False,
     "PFF analysis set"),
    ("pff_holdout", ["model/train_v1_holdout.py"], ["models/xg_v1_noWC22.txt"], False, "v1 without WC2022"),
    ("pff_eval", ["sources/pff_eval.py"], ["reports/pff_metrics.json"], False, "what PFF tracking adds"),
    ("wyscout_extract", ["sources/wyscout_extract.py"], ["data/wyscout/shots.parquet"], False,
     "Wyscout public shots (CC BY 4.0) in the StatsBomb schema (needs data/wyscout/)"),
    ("wyscout_base", ["sources/train_wyscout.py"], ["models/xg_wyscout_base.txt", "reports/wyscout_base_metrics.json"],
     False, "commercial-route model on Wyscout only, compared with every earlier model (< 1 min)"),
]
NAMES = [s[0] for s in STAGES]


def done(outputs):
    if outputs == ["data/.split_done"]:          # split writes a column, not a file
        try:
            import pyarrow.parquet as pq
            return "split" in pq.read_schema(ROOT / "data" / "shots.parquet").names
        except Exception:
            return False
    return all((ROOT / o).exists() for o in outputs)


def run(name, cmd):
    LOGS.mkdir(exist_ok=True)
    parts, cur = [], []
    for tok in cmd:                              # "&&" chains two scripts in one stage
        if tok == "&&":
            parts.append(cur); cur = []
        else:
            cur.append(tok)
    parts.append(cur)
    with open(LOGS / f"{name}.log", "w", encoding="utf-8") as log:
        for p in parts:
            proc = subprocess.Popen([sys.executable, "-u", *p], cwd=SRC, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
            for line in proc.stdout:
                print(f"  [{name}] {line}", end="", flush=True)
                log.write(line)
            if proc.wait() != 0:
                raise SystemExit(f"stage '{name}' failed (exit {proc.returncode}); see logs/{name}.log")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--only", nargs="+", choices=NAMES)
    ap.add_argument("--from", dest="start", choices=NAMES)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    if a.list:
        for name, _, outs, default, desc in STAGES:
            status = "done" if done(outs) else "todo"
            print(f"{name:12} {status:5} {'default ' if default else 'optional'}  {desc}")
        return
    if a.only:
        todo = [s for s in STAGES if s[0] in a.only]
    elif a.start:
        todo = STAGES[NAMES.index(a.start):]
        todo = [s for s in todo if s[3] or s[0] == a.start or (s[0].startswith("pff") and a.start.startswith("pff"))]
    else:
        todo = [s for s in STAGES if s[3]]

    for name, cmd, outs, _, desc in todo:
        if done(outs) and not a.force:
            print(f"- {name}: outputs exist, skipping (use --force to rerun)")
            continue
        if name.startswith("pff") and not (ROOT / "data" / "pff").exists():
            print(f"- {name}: data/pff/ not found, skipping (download the PFF dataset first)")
            continue
        print(f"> {name}: {desc}", flush=True)
        t = time.time()
        run(name, cmd)
        print(f"  {name} done in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
