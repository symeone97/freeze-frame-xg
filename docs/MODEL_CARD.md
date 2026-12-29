# Model card: shot → P(goal) (xG v1, v2, blend)

*Last updated 2026-12-23. All numbers are from `reports/*.json` and are rebuilt by `src/pipeline.py`.*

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
- **StatsBomb open data**, all competitions as of 2026-12-06: 3,961 matches and 101,227 shots, of which 99,713 are used (no penalties, no direct corners). 11.2% are goals, and 98.7% of shots have a freeze frame (median 13 players).
- The data mixes men's and women's football, and modern and historical matches. The `gender` input tells the model which one a shot comes from.
- **Split by match** (70/15/15, stratified by competition, seed 42). No match appears in two splits.

## Results (test set: 14,800 shots from 593 unseen matches; no penalties, no direct corners)
**Which shots count.** No penalties, and since 25 Dec 2026 no shots taken straight from a corner kick (`features.EXCLUDED_SHOT_TYPES`). StatsBomb logs a direct corner as a shot almost only when it goes in or the keeper touches it: 33 shots, 18 goals. The shot type gave the result away, and the old models put about 45% on a shot from the corner flag. All models were retrained and scored without them ([reports/corner_effect.json](../reports/corner_effect.json), `tests/corner_effect.py`):
- **Same accuracy on normal shots:** new vs old blend +0.0003 log loss on the same 14,800 test shots (CI −0.0001 to +0.0007), not significant. It is a correction, not an improvement.
- **Smaller lead:** the blend's gain over StatsBomb xG goes from +0.0058 to +0.0051 on the test set, and v1's from +0.0046 to +0.0035 in cross-validation. The gain after corners (play pattern) goes from +0.0085 to +0.0004: there is none.
- **Wide free kicks have a milder form of the same problem.** 29% of central free-kick shots are on target, but 49–63% of those taken more than 25 yards off centre: the ones that miss are mostly logged as crosses. There is no clean line to cut at, so they stay in. Without those more than 18 yards off centre the blend's gain is +0.0045 (CI +0.0022 to +0.0069).

| Model | Log loss ↓ | Brier ↓ | AUC ↑ |
|---|---|---|---|
| Constant (goal rate) | 0.3300 | 0.0918 | 0.500 |
| Distance + angle (logistic) | 0.2943 | 0.0835 | 0.734 |
| Physics score alone (2 fitted parameters) | 0.2815 | 0.0797 | 0.783 |
| LightGBM without player positions | 0.2705 | 0.0774 | 0.794 |
| **v1** | 0.2625 | 0.0754 | 0.812 |
| **v2 pure** | 0.2610 | 0.0748 | 0.813 |
| **v2 hybrid** | 0.2611 | 0.0751 | 0.815 |
| **Blend v1 + v2 hybrid** | **0.2609** | 0.0750 | 0.815 |
| StatsBomb's own xG | 0.2661 | 0.0753 | 0.802 |

The table below gives log-loss gains with 95% CIs from 2,000 match-level bootstrap resamples.

| Comparison | Gain | 95% CI |
|---|---|---|
| v1 vs StatsBomb xG | +0.0035 | +0.0011 to +0.0062 |
| Blend vs StatsBomb xG | +0.0051 | +0.0028 to +0.0077 |
| v2 pure vs v1 | +0.0015 | −0.0001 to +0.0032 (not significant) |
| Blend vs v1 | +0.0016 | +0.0010 to +0.0024 |

**Out-of-sample check on a whole tournament.** v1 was retrained with every World Cup 2022 match removed, then tested on 1,038 WC2022 shots. It scored 0.2652 against StatsBomb xG's 0.2711. The gap is +0.0059 with CI −0.0021 to +0.0148, so it is **not significant**.

## Robustness (grouped 5-fold cross-validation, v1)
One test split can be lucky, so v1 was also retrained 5 times on match-level folds (stratified by competition, seed 7). This gives every one of the 99,713 shots an out-of-fold prediction. Full tables are in `reports/robustness.md`, built by `src/model/robustness.py`.

- **Stable across folds.** v1 beats StatsBomb xG in every fold, by +0.0028 to +0.0049, and each fold's CI excludes zero. Pooled over all shots: v1 0.2611 vs StatsBomb 0.2645, gain +0.0035 (CI +0.0025 to +0.0044).
- **v1 only so far.** The same check for v2 and the blend is ready (`src/model/robustness_v2.py`) but has not been run.
- **Not only calibration.** StatsBomb's xG was recalibrated out-of-fold (a·logit + b fitted on the training folds). v1 still gains +0.0032 (CI +0.0023 to +0.0041), and its AUC is higher (0.814 vs 0.806). So v1 also ranks shots better.
- **Never significantly worse.** No subgroup has a CI showing v1 worse than StatsBomb.

| Where v1 is clearly better | Where there is no clear difference |
|---|---|
| Women's football (+0.004), men's (+0.003) | Headers (−0.000), shots after a corner (+0.001) |
| Free-kick shots (+0.015, see the note on wide ones), counters (+0.008), after a free kick (+0.005) | Premier League, Serie A, 1. Bundesliga, Champions League, Euro, Copa América |
| La Liga, Ligue 1, World Cup, FA WSL, Liga F, Women's World Cup | NWSL, Serie A Women, Women's Euro, Frauen Bundesliga, Indian Super League, matches before 2000 |

These are gains over recalibrated StatsBomb xG. With about 30 subgroups, one or two "clearly better" verdicts could be chance. The overall picture is what matters: **better on average, most on free-kick shots and counters, and level with StatsBomb on headers, after corners and in most top men's competitions.**

**Honest summary:** on unseen data, the models are as good as or slightly better than StatsBomb's public xG. Part of the in-sample gain is calibration: StatsBomb predicts slightly too few goals on this data (0.097 vs 0.102 observed). All models are well calibrated (`reports/*_calibration.png`).

## Commercial-route model: Wyscout-base
- **What it is:** LightGBM on shot location, head or foot, direct free kick, counter-attack and assist type (cross, corner, through ball). It has no player positions. `src/sources/train_wyscout.py`, `models/xg_wyscout_base.txt`.
- **Training data:** 29,967 non-penalty shots from the Wyscout public dataset (Pappalardo et al. 2019, CC BY 4.0): 2017/18 top-5 leagues and Euro 2016. Matches also in StatsBomb open data (WC 2018, Barcelona's La Liga 2017/18) are left out. **No StatsBomb data was used for training, early stopping or model choice.** StatsBomb data only scores the finished model.
- **Coordinates:** Wyscout percentages are mapped to StatsBomb units between pitch markings, using Wyscout's published dimensions. Wyscout's own penalties sit at x ≈ 89.4 instead of the nominal 90, about half a metre.
- **Results on the StatsBomb test set** (14,800 shots, [reports/wyscout_base_metrics.json](../reports/wyscout_base_metrics.json)):

  | Model | Log loss | AUC |
  |---|---|---|
  | Wyscout-base | 0.2800 | 0.774 |
  | Same features, trained on StatsBomb | 0.2765 | 0.782 |
  | StatsBomb xG | 0.2661 | 0.802 |
  | Blend | 0.2609 | 0.815 |

  - It beats distance + angle by +0.0143 (CI +0.0117 to +0.0170).
  - It is worse than StatsBomb xG by 0.0131 (CI 0.0096 to 0.0166).
  - Of the gap to the blend, 0.0035 is the change of data provider, 0.0060 is context Wyscout does not record, and 0.0096 is player positions.
- **Calibration:** 11.2% mean prediction against 10.2% observed on StatsBomb test. Recalibration gains only 0.0005.

## Limitations
- **Freeze frames are partial.** They hold the players near the action (median 13), not all 22. The model treats missing players as irrelevant.
- **No movement.** Freeze frames have no velocities. On 899 PFF WC2022 shots, adding movement gave +0.006 log loss, which is not significant (CI −0.004 to +0.015). It looks promising but is unproven.
- **Provider-specific.** Feeding the model PFF's positions for the same shots instead of StatsBomb's makes it significantly worse: 0.282 vs 0.265. The two providers place players about 0.7–1 m apart. **Retrain on the provider you will use.**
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
