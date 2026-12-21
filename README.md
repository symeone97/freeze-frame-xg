# Freeze-Frame xG: Physics-Prior LightGBM & Set Transformer

An open-research expected-goals (xG) engine that predicts `P(goal)` from shot geometry,
every visible player's position at the moment of the shot (freeze frames), and shot context.

- **Preprint / Technical Paper (DOI):** https://doi.org/10.5281/zenodo.25487798
- **Interactive What-If Demo (non-commercial):** https://huggingface.co/spaces/asymeonidis/freeze-frame-xg-whatif

## Key Results (Test Set: 14,805 non-penalty shots, 593 unseen matches)

| Model | Log loss ↓ | Brier ↓ | AUC ↑ |
|---|---:|---:|---:|
| Distance + angle (logistic) | 0.2948 | 0.0836 | 0.733 |
| Physics score alone (2 fitted params) | 0.2821 | 0.0798 | 0.782 |
| LightGBM without player positions | 0.2706 | 0.0774 | 0.794 |
| **v1:** LightGBM + freeze-frame physics prior | 0.2628 | 0.0755 | 0.812 |
| **v2 pure:** Set Transformer (raw positions only) | 0.2615 | 0.0749 | 0.812 |
| **v2 hybrid:** Set Transformer + physics features | 0.2617 | 0.0752 | 0.815 |
| **Blend (v1 + v2 hybrid)** | **0.2613** | **0.0751** | **0.815** |
| StatsBomb public xG (reference) | 0.2671 | 0.0754 | 0.801 |

- **Blend vs StatsBomb xG:** +0.0058 log loss (95% match-bootstrap CI: +0.0031 to +0.0089).
- **Grouped 5-fold CV (99,746 shots):** v1 0.2614 vs StatsBomb 0.2660 (+0.0046, CI +0.0035 to +0.0058), positive in every fold and robust to out-of-fold recalibration (+0.0044).
- **Cross-provider shift (PFF WC2022 tracking):** feeding PFF coordinates directly into a StatsBomb-trained model degrades log loss by ~0.015 (0.283 vs 0.268), highlighting why models must be calibrated or retrained per tracking provider.
- **Commercial-clean baseline (Wyscout CC BY 4.0):** 0.2803 log loss on the same test set (decomposing the 0.0190 gap to Blend into 0.0035 provider shift, 0.0062 missing context flags, and 0.0093 player positions).
- **Player finishing repeatability:** split-half correlation of xG/shot is **0.69**, whereas goals minus xG per shot is only **0.09** (n = 90 players with 50+ shots per half).

## Quick Start

```bash
python -m venv .venv
# Activate venv, then:
pip install -r requirements.txt

# Run the interactive What-If web tool (uses pre-trained weights in models/)
python src/app.py
# Open http://127.0.0.1:7860

# Or reproduce the entire training & evaluation pipeline from scratch:
python src/pipeline.py --list
python src/pipeline.py
```

## Project Layout

```
src/
  pipeline.py         reproducible end-to-end training & evaluation runner
  app.py              interactive What-If web server (synthetic scenarios, no raw data served)
  model/              physics prior & features, split, v1 LightGBM, v2 Set Transformer, CV & player analysis
  sources/            StatsBomb open data, PFF WC2022 tracking, Wyscout CC BY 4.0 loaders
web/                  interactive SVG What-If pitch UI
models/               trained model weights (StatsBomb-trained models are non-commercial only)
reports/              JSON metrics, calibration curves, subgroup robustness tables
docs/                 literature review and model card
```

## Data Licences & Attribution

- **StatsBomb Open Data:** Used under the StatsBomb Public Data User Agreement (**non-commercial research and educational use only**). Models trained on StatsBomb open data (`xg_v1.txt`, `v2_hybrid_s*.pt`) are derived works and **cannot be used commercially**. The official Hudl StatsBomb logo is included in `web/static/hudl-statsbomb-logo-black.png` and displayed in the demo footer per Clause 1.4.
- **Wyscout Public Dataset** (Pappalardo et al., 2019, *Scientific Data* 6:236): Released under **CC BY 4.0**. `models/xg_wyscout_base.txt` is trained exclusively on Wyscout data (excluding matches overlapping with StatsBomb open data).
- **PFF FC World Cup 2022:** Used strictly for optional research validation.
- **Code Licence:** MIT (code only; does not override upstream data licences for trained weights).
