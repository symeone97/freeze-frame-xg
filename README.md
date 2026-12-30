# Freeze-Frame xG: Physics-Prior LightGBM & Set Transformer

An open-research expected-goals (xG) engine that predicts `P(goal)` from shot geometry,
every visible player's position at the moment of the shot (freeze frames), and shot context.

- **Preprint / Technical Paper (Version 2, corrected; DOI):** https://doi.org/10.5281/zenodo.25786769
- **Interactive What-If Demo (non-commercial):** https://huggingface.co/spaces/asymeonidis/freeze-frame-xg-whatif

> **Correction (December 2026).** The first release included 33 shots taken straight from a corner kick. StatsBomb logs those almost only when they go in or the keeper touches them (18 of 33 were goals), so the shot type gave the result away. They are now excluded and every model was retrained. The Blend's gain over StatsBomb xG goes from +0.0058 to +0.0051 log loss, and **the +0.0091 gain on corners in Version 1 of the preprint is withdrawn**. Details: `reports/corner_effect.json`.

## Key Results (Test Set: 14,800 shots, 593 unseen matches; no penalties, no direct corners)

| Model | Log loss ↓ | Brier ↓ | AUC ↑ |
|---|---:|---:|---:|
| Distance + angle (logistic) | 0.2943 | 0.0835 | 0.734 |
| Physics score alone (2 fitted params) | 0.2815 | 0.0797 | 0.783 |
| LightGBM without player positions | 0.2705 | 0.0774 | 0.794 |
| **v1:** LightGBM + freeze-frame physics prior | 0.2625 | 0.0754 | 0.812 |
| **v2 pure:** Set Transformer (raw positions only) | 0.2610 | 0.0748 | 0.813 |
| **v2 hybrid:** Set Transformer + physics features | 0.2611 | 0.0751 | 0.815 |
| **Blend (v1 + v2 hybrid)** | **0.2609** | **0.0750** | **0.815** |
| StatsBomb public xG (reference) | 0.2661 | 0.0753 | 0.802 |

- **Blend vs StatsBomb xG:** +0.0051 log loss (95% match-bootstrap CI: +0.0028 to +0.0077), small but significant. On Brier score the two are practically level.
- **Grouped 5-fold CV (99,713 shots):** v1 0.2611 vs StatsBomb 0.2645 (+0.0035, CI +0.0025 to +0.0044), positive in every fold and robust to out-of-fold recalibration (+0.0032). Largest gains on free-kick shots and counter-attacks; no clear difference on headers, after corners or in several top men's competitions.
- **Cross-provider shift (PFF WC2022 tracking):** feeding PFF coordinates directly into a StatsBomb-trained model degrades log loss by 0.017–0.019 (0.282–0.284 vs 0.265), highlighting why models must be calibrated or retrained per tracking provider.
- **Commercial-clean baseline (Wyscout CC BY 4.0):** 0.2800 log loss on the same test set (the 0.0191 gap to Blend splits into 0.0035 provider shift, 0.0060 missing context flags, and 0.0096 player positions).
- **Player finishing repeatability:** split-half correlation of xG/shot is **0.69**, whereas goals minus xG per shot is only **0.08** (n = 90 players with 50+ shots per half).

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
