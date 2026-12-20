# Model card: shot → P(goal) (xG v1, v2, blend)

*Last updated 2026-12-07. All numbers are from `reports/*.json` and are rebuilt by `src/pipeline.py`.*

## What it does
Given a shot, the model returns the probability that it becomes a goal. The inputs are:
- where the shot is taken from
- the positions of the other players at that moment (StatsBomb "freeze frame")
- shot context: body part, technique, play pattern, assist type and a few flags

Penalties are excluded; they convert at a near-constant ≈ 0.77.

| Model | What it is | Code |
|---|---|---|
| **v1** | LightGBM on geometry, ~20 "physics" features from the freeze frame (blocked share of the goal, keeper reach vs ball flight time, pressure) and context | `src/model/features.py`, `src/model/train_v1.py` |
| **v2** | Set transformer that reads every player as a token, ensemble of 3 seeds with left/right flip augmentation. "Pure" sees no physics features; "hybrid" also gets the v1 physics features. | `src/model/v2_model.py`, `src/model/train_v2.py` |
| **Blend** | Average of v1 and v2-hybrid in log-odds. The app's default. | `src/app.py`, `src/model/eval_v2.py` |

## Training data
- **StatsBomb open data**, all competitions as of 2026-12-06: 3,961 matches and 101,227 shots, of which 99,746 are non-penalty. 11.2% are goals, and 98.7% of shots have a freeze frame (median 13 players).
- The data mixes men's and women's football, and modern and historical matches. The `gender` input tells the model which one a shot comes from.
- **Split by match** (70/15/15, stratified by competition, seed 42). No match appears in two splits.

## Results (test set: 14,805 non-penalty shots from 593 unseen matches)
| Model | Log loss ↓ | Brier ↓ | AUC ↑ |
|---|---|---|---|
| Constant (goal rate) | 0.3302 | 0.0919 | 0.500 |
| Distance + angle (logistic) | 0.2948 | 0.0836 | 0.733 |
| Physics score alone (2 fitted parameters) | 0.2821 | 0.0798 | 0.782 |
| LightGBM without player positions | 0.2706 | 0.0774 | 0.794 |
| **v1** | 0.2628 | 0.0755 | 0.812 |
| **v2 pure** | 0.2615 | 0.0749 | 0.812 |
| **v2 hybrid** | 0.2617 | 0.0752 | 0.815 |
| **Blend v1 + v2 hybrid** | **0.2613** | 0.0751 | 0.815 |
| StatsBomb's own xG | 0.2671 | 0.0754 | 0.801 |

The table below gives log-loss gains with 95% CIs from 2,000 match-level bootstrap resamples.

| Comparison | Gain | 95% CI |
|---|---|---|
| v1 vs StatsBomb xG | +0.0044 | +0.0016 to +0.0076 |
| Blend vs StatsBomb xG | +0.0058 | +0.0031 to +0.0089 |
| v2 pure vs v1 | +0.0013 | −0.0003 to +0.0029 (not significant) |
| Blend vs v1 | +0.0015 | +0.0008 to +0.0021 |

**Out-of-sample check on a whole tournament.** v1 was retrained with every World Cup 2022 match removed, then tested on 1,038 WC2022 shots. It scored 0.2680 against StatsBomb xG's 0.2711. The gap is +0.0031 with CI −0.0054 to +0.0120, so it is **not significant**.

## Robustness (grouped 5-fold cross-validation, v1)
One test split can be lucky, so v1 was also retrained 5 times on match-level folds (stratified by competition, seed 7). This gives every one of the 99,746 non-penalty shots an out-of-fold prediction. Full tables are in `reports/robustness.md`, built by `src/model/robustness.py`.

- **Stable across folds.** v1 beats StatsBomb xG in every fold, by +0.0037 to +0.0063, and each fold's CI excludes zero. Pooled over all shots: v1 0.2614 vs StatsBomb 0.2660, gain +0.0046 (CI +0.0035 to +0.0058).
- **Not only calibration.** StatsBomb's xG was recalibrated out-of-fold (a·logit + b fitted on the training folds). v1 still gains +0.0044 (CI +0.0033 to +0.0056), and its AUC is higher (0.814 vs 0.805). So v1 also ranks shots better.
- **Never significantly worse.** No subgroup has a CI showing v1 worse than StatsBomb.

| Where v1 is clearly better | Where there is no clear difference |
|---|---|
| Women's football (+0.007), men's (+0.003) | Headers (−0.000) |
| Free-kick shots (+0.015), corners (+0.009), counters (+0.008) | Top men's competitions: Premier League, Serie A, 1. Bundesliga, Champions League, World Cup, Euro, Copa América |
| La Liga, Ligue 1, FA WSL, Frauen Bundesliga, Liga F, Women's World Cup, Indian Super League | NWSL, Serie A Women, Women's Euro, matches before 2000 |

These are gains over recalibrated StatsBomb xG. With about 30 subgroups, one or two "clearly better" verdicts could be chance. The overall picture is what matters: **better on average, mostly in women's football and set pieces, and level with StatsBomb in the top men's competitions.**

**Honest summary:** on unseen data, the models are as good as or slightly better than StatsBomb's public xG. Part of the in-sample gain is calibration: StatsBomb predicts slightly too few goals on this data (0.097 vs 0.102 observed). All models are well calibrated (`reports/*_calibration.png`).

## Commercial-route model: Wyscout-base
- **What it is:** LightGBM on shot location, head or foot, direct free kick, counter-attack and assist type (cross, corner, through ball). It has no player positions. `src/sources/train_wyscout.py`, `models/xg_wyscout_base.txt`.
- **Training data:** 29,967 non-penalty shots from the Wyscout public dataset (Pappalardo et al. 2019, CC BY 4.0): 2017/18 top-5 leagues and Euro 2016. Matches also in StatsBomb open data (WC 2018, Barcelona's La Liga 2017/18) are left out. **No StatsBomb data was used for training, early stopping or model choice.** StatsBomb data only scores the finished model.
- **Coordinates:** Wyscout percentages are mapped to StatsBomb units between pitch markings, using Wyscout's published dimensions. Wyscout's own penalties sit at x ≈ 89.4 instead of the nominal 90, about half a metre.
- **Results on the StatsBomb test set** (14,805 shots, [reports/wyscout_base_metrics.json](../reports/wyscout_base_metrics.json)):

  | Model | Log loss | AUC |
  |---|---|---|
  | Wyscout-base | 0.2803 | 0.774 |
  | Same features, trained on StatsBomb | 0.2768 | 0.782 |
  | StatsBomb xG | 0.2671 | 0.801 |
  | Blend | 0.2613 | 0.815 |

  - It beats distance + angle by +0.0145 (CI +0.0119 to +0.0172).
  - It is worse than StatsBomb xG by 0.0131 (CI 0.0096 to 0.0166).
  - Of the gap to the blend, 0.0035 is the change of data provider, 0.0062 is context Wyscout does not record, and 0.0093 is player positions.
- **Calibration:** 11.2% mean prediction against 10.2% observed on StatsBomb test. Recalibration gains only 0.0005.

## Limitations
- **Freeze frames are partial.** They hold the players near the action (median 13), not all 22. The model treats missing players as irrelevant.
- **No movement.** Freeze frames have no velocities. On 899 PFF WC2022 shots, adding movement gave +0.006 log loss, which is not significant (CI −0.004 to +0.015). It looks promising but is unproven.
- **Provider-specific.** Feeding the model PFF's positions for the same shots instead of StatsBomb's makes it significantly worse: 0.283 vs 0.268. The two providers place players about 0.7–1 m apart. **Retrain on the provider you will use.**
- **Annotator flags.** `open_goal` and `one_on_one` are StatsBomb annotations, not computed from positions. They carry weight, so check them when the input comes from elsewhere.
- **Out of range.** Situations the training data rarely contains give unreliable output. Examples are shots with no keeper in the frame and frames with very few players. The app warns in these cases.
- **Not a finishing-skill metric.** xG models carry biases that can be confused with finishing ability (Davis & Robberechts, 2024). Goals minus xG per player needs shrinkage and uncertainty before anyone draws conclusions.
- **Reproducibility.** v1 is deterministic: identical model file on every run. v2 training on CPU uses fixed seeds but is not bit-for-bit deterministic, so expect differences in the 4th decimal.

## Data licences and allowed use
- **StatsBomb open data** is covered by the Public Data User Agreement in the `statsbomb/open-data` repo (LICENSE.pdf, updated 8 Sep 2023). It allows non-commercial use only, and that covers analysis derived from the data (clause 1.2.2). Published work must show the StatsBomb logo (clause 1.4). The data may not be sold or licensed (clause 7). **The trained models in `models/` are derived from this data, so they cannot be sold.** The code and method are separate from the data.
- **The app's "Load a real shot"** serves raw StatsBomb rows. Keep the attribution, and check the licence before hosting the app publicly.
- **PFF FC World Cup 2022 data:** no licence is stated on PFF's pages. Check the terms that came with the download before any public use.
- **Wyscout public dataset:** CC BY 4.0, as stated in the paper (Scientific Data 6:236); the figshare licence field is empty. Commercial use is allowed with attribution: cite the paper and the dataset DOI, link the licence, and say the data were changed. Record: `reports/wyscout_licence_check.json`. `models/xg_wyscout_base.txt` is trained only on it.
- **Commercial use:** retrain the same pipeline on licensed data (Hudl StatsBomb, Opta, SkillCorner, …) or on a client's own data.

## How to reproduce
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\pipeline.py          # everything missing; about 2.5 h on CPU, mostly v2
.\.venv\Scripts\python.exe src\pipeline.py --list   # what is done / to do
```
