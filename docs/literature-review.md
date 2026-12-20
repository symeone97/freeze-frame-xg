# Shot → goal probability model: literature review & proposed stack

*Written 2026-12-06. Goal: given the shot location and the positions of all players at the moment of the shot, output P(goal).*

In the literature this is an **expected goals (xG)** model. The specific version we want, one that uses every player's position and not only the shot location, is usually called a **freeze-frame xG** or **tracking-data xG** model.

---

## 1. Short answer: what the stack should look like

```
 ┌──────────────────────────────────────────────────────────────┐
 │ DATA        StatsBomb open data (events + shot freeze frames) │  ← main training set
 │             + small open tracking sets (DFL, PFF, SkillCorner)│  ← velocities / validation
 │             + (later) video → positions via SoccerNet GSR     │  ← optional, expensive
 ├──────────────────────────────────────────────────────────────┤
 │ LOADING     kloppy / statsbombpy → one coordinate system (m)  │
 ├──────────────────────────────────────────────────────────────┤
 │ "PHYSICS"   hand-written, cheap, deterministic features:      │
 │             geometry (distance, angle, open goal mouth)       │
 │             shot-cone blocking by defenders                   │
 │             time-to-intercept (Spearman/Shaw kinematics)      │
 │             keeper reach vs. ball flight time                 │
 ├──────────────────────────────────────────────────────────────┤
 │ LEARNED     v1: gradient-boosted trees on those features      │
 │             v2: GNN / set-transformer over the 22 players     │
 │             + calibration (isotonic / Platt)                  │
 ├──────────────────────────────────────────────────────────────┤
 │ COMPUTE     laptop for v1; Modal (GPU) for v2 sweeps & video  │
 └──────────────────────────────────────────────────────────────┘
```

**Main takeaway:** you do **not** need a physics engine like MuJoCo, Bullet or Google Research Football. A simulator has a large sim-to-real gap and nobody in the xG literature uses one. The physics that matters is low-dimensional and can be computed directly:

- how much of the goal mouth the shooter can see
- how quickly each defender and the keeper can get into the ball's path
- how long the ball takes to arrive

Those quantities are best used as **features** (a "physics prior") inside a data-driven model.

---

## 2. What exists: the main lines of work

### 2.1 Classic xG (location + event context)
- Logistic regression / GBMs on distance, angle, body part, assist type, situation (open play, set piece, counter). This is the industry baseline used by Opta and Hudl StatsBomb.
- **Bajons & Harringer (2025), *One xG model to rule them all?*** tests Hudl StatsBomb's xG for calibration. Their conclusion is that no single xG model is best and the model should be fitted to the use case. They evaluate with calibration plots and log loss, and that is the evaluation setup we should copy.
- **Davis & Robberechts (2024), biases in xG models** shows that xG models carry biases that get confused with finishing skill. This matters if we later use the model to rate players.
- **Bayes-xG (2023)** uses a hierarchical Bayesian model to correct xG for player and position.

### 2.2 xG with player positions (what we want)
- **Lucey et al. (2015), *Quality vs Quantity*** (Disney Research, MIT Sloan). This is the first well-known tracking-based shot model. It adds defender proximity and "strategic" features and shows a clear gain over location-only xG.
- **Anzer & Bauer (2021), Frontiers**: a goal-probability model on synchronized tracking and event data from the Bundesliga, using GBMs with features such as pressure on the shooter, keeper position and blocking defenders. At publication it reported better accuracy than earlier published xG models. **This is the closest template for what we want to build.**
- **Hewitt & Karakuş (2023)**: xG from distance, angle and the opponents around the shooter, plus position-adjusted xG.
- **Recent freeze-frame work (2026)**: a Politecnico di Milano thesis and a Wharton preprint both build xG from StatsBomb freeze frames with engineered "defensive geometry" features. The Wharton cleaned set has about 87k shots, about 11% of them goals, and about 1.1M player-position points. This confirms that freeze frames are enough to get the "all player positions" signal.

### 2.3 Physics / kinematics models of football
These papers give us the "physics engine" part, in a form that is a few lines of numpy:
- **Spearman et al. (2017), *Physics-based modeling of pass probabilities*** and **Spearman (2018), *Beyond Expected Goals*** (off-ball scoring opportunities). Each player gets a reaction time, then runs at top speed toward the ball. Ball control is modelled as a stochastic arrival process. The results are *pitch control* and *time-to-intercept*.
- **Shaw's simplification** (widely used, e.g. in Laurie Shaw's Friends-of-Tracking code) keeps the current velocity for about 0.7 s of reaction time, then runs at max speed. Bekkers' *Pressing Intensity* (2025) reuses this as time-to-intercept.
- **Fernández & Bornn (2018), *Wide Open Spaces*** is a Gaussian-based pitch-control alternative.
- **Individual top speeds (2025, LaLiga)** shows that pitch control changes noticeably when per-player max speed replaces a single constant.
- **Ball flight:** for v1, a shot is a straight line at about 20–30 m/s (from 16 m that is about 0.6 s). Drag and Magnus are only worth adding for a *post-shot* model (one that knows where the ball went) or for simulating curled shots. No xG paper found needs them.

### 2.4 Deep learning on player sets / graphs
- **TacticAI (Wang et al., 2024, Nature Communications; DeepMind × Liverpool)**: a GNN on corner-kick tracking data. Its relevant idea is to build pitch **reflection symmetry** into the model and data augmentation.
- **Sahasrabudhe & Bekkers (2023), GNN for counter-attacks** (MIT Sloan) and the open-source **`unravelsports`** library that turns tracking frames into graphs.
- **Permutation-invariant set models** (Deep Sets, set transformers) are used for basketball and soccer possession models. Player order must not matter.
- **GNN xG specifically**: only informal projects so far. One blog-level GCN reaches 0.90 Spearman correlation with StatsBomb xG but performs worse than it. A **GNN/set-transformer freeze-frame xG model is an open gap in the literature**, which makes it a reasonable v2 / research contribution.

### 2.5 Getting positions from video
- **SoccerNet Game State Reconstruction (Somers et al., CVPRW 2024)** turns broadcast video into a 2D minimap with every player's pitch position, team and jersey number. The dataset has 200 clips and about 2.4M annotated positions.
- **Golovkin et al. (CVPRW 2025)**: the top GSR pipeline (detection → tracking → homography to pitch coordinates).
- This works, but the output is noisy, off-camera players are missing, and it is GPU-heavy. It is a separate project, not something to start with.

---

## 3. Training data: what to use

| Source | What you get | Size (shots) | Cost | Use for |
|---|---|---|---|---|
| **StatsBomb open data** (`statsbombpy`) | Events. Every shot has a **freeze frame** with x,y of the players (teammate/opponent/keeper). 360 frames for some tournaments. | Tens of thousands (≈87k after cleaning per Wharton preprint) | Free | **Main training set** |
| Wyscout public dataset (Pappalardo et al., 2019) | Events only, no other players | ~40k+ | Free | Location-only baseline |
| **PFF FC World Cup 2022** | Broadcast tracking + events, all 64 matches | ~1.5–2k | Free | Velocities, validation, fine-tuning |
| **DFL / IDSSE (Bassek et al., 2025, Scientific Data)** | TRACAB optical tracking 25 fps + official events, 7 Bundesliga matches 2022/23 | ~150–200 | Free | Clean tracking test set |
| **SkillCorner open data** | Broadcast tracking, 10 A-League 2024/25 matches | ~200–250 | Free | Extra tracking test set |
| Metrica Sports sample games | Tracking + events, 3 anonymized games | ~70 | Free | Quick prototyping (Friends-of-Tracking code) |
| SoccerNet video + GSR | Positions you extract yourself | Unlimited in theory | GPU + effort | Later, if we outgrow the open data |

Key points:
- **Freeze frames are the main source.** Full tracking adds velocities, but the open tracking sets have only a few thousand shots in total, which is too few to train a position-aware model from scratch. Use tracking to (a) test whether velocity features help and (b) validate.
- **Split by match**, never by shot. Shots from the same match leak information.
- Treat **penalties** separately (constant ≈ 0.76–0.79) and probably **headers** too, or at least add a body-part feature.
- **Augment** by flipping the pitch across its long axis.
- Goals are about 10–11% of shots, so evaluate with **log loss, Brier score and a calibration curve**, not accuracy.

Tools: `kloppy` loads StatsBomb, PFF, SkillCorner, DFL, Metrica and others into one coordinate system. `mplsoccer` handles plots. `socceraction` handles event-data pipelines. `databallpy` and `floodlight` cover tracking.

---

## 4. "Physics prior" features (v1 feature list)

All are computed from the freeze frame in pitch metres:

1. **Geometry:** distance to the goal centre, angle subtended by the posts, shot x/y.
2. **Shot cone:** number of defenders inside the triangle (ball, left post, right post), and the **fraction of the goal mouth not blocked** (cast rays from the ball to N points on the goal line and treat each defender as a disc of about 0.4–0.5 m radius).
3. **Keeper:** distance from the goal line, offset from the ball–goal-centre line, and the angle the keeper covers.
4. **Pressure:** nearest-defender distance, defenders within 2/5 m, and min time-to-intercept of any defender to the shooter (Shaw model).
5. **Physics-based save prior:** for each target point on the goal mouth, compute ball travel time at about 25 m/s and keeper time-to-reach (reaction ≈ 0.2–0.3 s plus a lateral dive at a fixed speed with about 2.5 m reach). Average P(unblocked and keeper can't reach) over target points. **This one number on its own is a "physics xG"**, and it becomes a strong feature for the GBM.
6. **Context:** body part, open play / set piece / counter, first-time, under pressure, assist type.

v2 replaces most of 2–4 with a learned model. Each player becomes a node (x, y, team, is_keeper, and velocity if tracking is available), the shooter and ball are special nodes, and a GNN or set transformer is trained on top. The physics prior is kept as an extra input.

---

## 5. Proposed roadmap

1. **Data:** pull all StatsBomb open-data shots and their freeze frames into a parquet table (`statsbombpy`/`kloppy`). Add a match-level train/val/test split.
2. **Baseline:** logistic regression on distance and angle. Log loss and Brier score are the scores to beat.
3. **v1:** LightGBM/XGBoost with the §4 features, plus a calibration curve and SHAP plots. Compare against StatsBomb's own `shot_statsbomb_xg` as a reference.
4. **Interactive "what-if" tool:** drag the shooter and players on a pitch and see P(goal) update. This is the product the original idea describes.
5. **v2:** GNN/set-transformer on the freeze frames (PyTorch Geometric), trained on **Modal** GPUs for hyperparameter sweeps. Test on PFF/DFL tracking shots.
6. **Optional:** a video → positions pipeline (SoccerNet GSR) on Modal, to add data or to run the model on arbitrary clips.

Modal is not needed until step 5. Steps 1–4 run on a laptop in minutes.

---

## Sources
- [Bajons & Harringer (2025) – One xG model to rule them all?](https://static.hudl.com/craft/performance-insights-research-stage/2025/One-xG-model-to-rule-them-all_-Robert-Bajons-Tobias-Harringer.pdf)
- [Davis & Robberechts – Biases in expected goals models](https://dtai.cs.kuleuven.be/sports/blog/biases-in-expected-goals-models-confound-finishing-ability)
- [Bayes-xG (arXiv 2311.13707)](https://arxiv.org/pdf/2311.13707)
- [Anzer & Bauer (2021) – goal scoring probability model with positional + event data](https://pmc.ncbi.nlm.nih.gov/articles/PMC8056301)
- [Hewitt & Karakuş (2023) – xG with surrounding players (arXiv 2301.13052)](https://arxiv.org/pdf/2301.13052v2.pdf)
- [Romano (2026) – freeze-frame xG thesis, PoliMi](https://www.politesi.polimi.it/retrieve/79a2e807-ec50-4951-be79-6bc203a1bc0b/2026_03_Romano_Thesis.pdf)
- [Singh (2026) – Dynamic defensive geometry xG, Wharton](https://wsb.wharton.upenn.edu/wp-content/uploads/2026/05/Integrating-Dynamic-Defensive-Geometry-and-Match-State-Context-in-Probabilistic-Shot-Quality-Assessment_-An-Advanced-Expected-Goals-Modeling-Framework_Singh.pdf)
- [Beyond Expected Goals: probabilistic shot occurrence (arXiv 2512.00203)](https://arxiv.org/html/2512.00203v2)
- [Bekkers (2025) – Pressing Intensity, time-to-intercept (arXiv 2501.04712)](https://arxiv.org/pdf/2501.04712)
- [Pitch control & individual top speed (arXiv 2504.18250)](https://arxiv.org/pdf/2504.18250)
- [SFU pitch control paper](https://www.sfu.ca/~tswartz/papers/pitch_control.pdf)
- [GCN xG blog project](https://gaborellana.github.io/jekyll/update/2024/06/04/follow-up-xG-project.html)
- [GoalNet – GNN for pivotal players (arXiv 2503.09737)](https://arxiv.org/html/2503.09737v1)
- [Permutation-invariant GNNs for sports (arXiv 2207.14124)](https://arxiv.org/pdf/2207.14124)
- [SoccerNet Game State Reconstruction (Somers et al. 2024)](https://arxiv.org/html/2404.11335v1)
- [From Broadcast to Minimap (Golovkin et al., CVPRW 2025)](https://arxiv.org/html/2504.06357v1)
- [SoccerNet 2025 challenge results](https://arxiv.org/html/2508.19182v1)
- [SkillCorner open data](https://skillcorner.github.io/opendata/)
- [PFF FC 2022 World Cup dataset](https://www.blog.fc.pff.com/blog/pff-fc-release-2022-world-cup-data)
- [DFL/IDSSE dataset on Hugging Face](https://huggingface.co/datasets/pysport/idsse-data/blob/main/README.md)
- [databallpy](https://github.com/alek050/databallpy)

The following are cited from background knowledge, not from this session's searches: Lucey et al. 2015 (*Quality vs Quantity*), Spearman 2017/2018, Fernández & Bornn 2018, TacticAI (Wang et al. 2024), Sahasrabudhe & Bekkers 2023, Pappalardo et al. 2019 (Wyscout dataset), kloppy, mplsoccer, socceraction, unravelsports. Verify them before citing formally.
