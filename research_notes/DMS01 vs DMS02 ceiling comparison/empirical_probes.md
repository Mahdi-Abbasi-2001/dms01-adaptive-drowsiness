# Empirical ceiling probes: DMS-01 (EAR drowsiness) vs DMS-02 (1 Hz vehicle signals)

All numbers come from local experiments. Scripts and raw outputs are in
`../research_notes/probes/` (abbreviated below as `probes/`).

**Environment:** Python 3, sklearn 1.9.0, lightgbm 4.7.0, and torch 2.14 (CPU) are installed. Nothing was pip-installed.

**Evaluation:** every result is leave-one-driver-out (LODO) unless stated otherwise. Training rows are subsampled (every 3rd frame for DMS-01, every 2nd second for DMS-02).

**Models:** DMS-01 uses sklearn HistGradientBoosting (300 iterations, learning rate 0.05, min_samples_leaf 200). DMS-02 uses LightGBM (300 trees, learning rate 0.03, 31 leaves, colsample 0.5, `class_weight='balanced'` unless noted). The DMS-02 HGB version was about 10x slower and was replaced.

**Causality:** all features use within-sequence or within-trip causal rolling windows (pandas `rolling`/`expanding` with `min_periods=1`). No scenario name, frame number, driver ID, ratio, or lat/lon is used as an input.

---

## Q1. DMS-01: how far does a rich causal EAR model get beyond threshold/PERCLOS baselines, and what does self-calibration buy (probes 1 and 2)?

### Takeaway
Simple thresholds and PERCLOS are at chance under LODO (pooled AUROC 0.49–0.63). A rich causal model with causal self-calibration reaches pooled AUROC about 0.79, worst-driver AUROC about 0.70, and macro-F1 about 0.72.

Causal self-calibration (EAR divided by the sequence's past 90th percentile) beats *oracle* per-driver z-scoring on worst-driver AUROC (0.68–0.70 vs 0.57). Calibration is therefore not the bottleneck: the oracle bound is already reached. Recall at 5% false-alarm rate stays low (0.1–0.37 on average, worst driver near 0).

### Cited Findings
Data: 65,929 frames, 4 drivers (001, 002, 005, 006), 27 sequences (driver × glasses × scenario), 54.6% drowsy. Driver 006 has only 3 sequences and no noglasses sequences. — [probes/dms01_probes.py, dms01_probes.out](probes/dms01_probes.out)

LODO results:

| Model | Pooled AUROC | Per-driver AUROC (001/002/005/006) | Worst | Mean recall@5% FAR (worst) | Mean macro-F1 (worst) |
|---|---|---|---|---|---|
| B0 −EAR (instantaneous) | 0.588 | .571/.556/.595/.740 | .556 | .065 (.016) | .558 (.502), threshold set on training drivers |
| B1 PERCLOS 30 s, EAR<0.21 | 0.494 | .402/.547/.481/.608 | .402 | .028 (0) | .510 (.480) |
| B2 PERCLOS 60 s | 0.495 | .340/.567/.488/.520 | .340 | .024 (0) | .438 (.219) |
| B3 PERCLOS 30 s, self-calibrated | 0.499 | .567/.500/.455/.464 | .455 | .027 (0) | .531 (.488) |
| B4 −mean EAR 60 s | 0.626 | .583/.603/.686/.831 | .583 | .023 (0) | .445 (.372) |
| M rich, raw EAR (no normalisation) | 0.701 | .763/.607/.752/.782 | .607 | .097 (0) | .668 (.589) |
| M rich, causal self-calibration | 0.754 | .747/.681/.851/.842 | .681 | **.369 (.294)** | .699 (.611) |
| **M rich, raw + causal self-calibration** | **0.791** | .779/.698/.893/.868 | **.698** | .306 (.070) | **.724 (.642)** |
| M rich, ORACLE driver z-score | 0.753 | .824/.775/.769/.572 | .572 | .162 (.003) | .665 (.473) |
| M rich, raw + ORACLE z | 0.734 | .838/.640/.822/.648 | .640 | .226 (0) | .613 (.462) |

Feature sets (116–170 features per variant):
- EAR value and differences at lags 1, 5, 15 and 30.
- Rolling mean, std, min, q10, q50 and q90 over 15, 30, 90, 300 and 900 frames.
- Slopes.
- Three closure thresholds, each with: PERCLOS over 30–1800 frames, blink rate and mean blink duration, current closure run length, maximum run, and the fraction of long closures (≥0.5 s).

For self-calibration, the baselines are an expanding q90 and a 1800-frame rolling q90 of past EAR within the sequence. — [probes/dms01_common.py](probes/dms01_common.py)

Seed and subsample variance of the best model across 3 reruns:
- Per-driver AUROC ranges: 001 0.77–0.80, 002 0.68–0.70, 005 0.88–0.89, 006 0.86–0.88.
- Pooled AUROC: 0.787–0.799.
- Differences of about 0.02 are therefore noise.

— [probes/dms01_followup.out](probes/dms01_followup.out)

### Inferences
- PERCLOS is useless here because "drowsy" in this dataset (NTHU-DDD style acted scenarios) is not mainly long eye closure. Mean EAR differs only slightly between classes per driver, for example driver 001 at 0.292 vs 0.275 with *larger* std for alert frames.
- The rich model's gain comes from distributional and temporal features plus self-calibration.
- An oracle normalisation of the driver offset does not help the worst driver. The remaining error is sequence-level (glasses vs noglasses, session), not driver-level.

### Gaps
- No deep sequence model (TCN/GRU) was tried. Given the findings in Q2, it is unlikely to change the picture much.
- Macro-F1 uses a 0.5 threshold. No threshold tuning was done.

## Q2. DMS-01: personalised upper bound, EAR-invisible labels, and label structure (probes 3, 4 and 5)

### Takeaway
DMS-01 labels are largely **sequence identity plus position in the sequence**:
- Nonsleepy videos are all 0.
- Sleepy videos are about 0 for roughly the first 300–600 frames, then 1.

Identity and position alone give an AUROC of 0.95, while the EAR model gets 0.79. Once the first 30 s of each sequence are removed, within-sequence discrimination by the EAR model drops to about chance: median AUROC 0.60 over the 7 still-mixed sequences.

Even a personalised optimistic ceiling (driver seen in training, random 60 s blocks) only reaches a pooled AUROC of 0.83, with per-driver values of 0.71–0.90. So the realistic ceiling under LODO is about 0.80–0.83 AUROC, and the current model is already at 0.79. **Little headroom remains.**

### Cited Findings
Label structure (probe 5):
- Nonsleepy sequences have 0 label switches, except 005_glasses with 2.
- sleepyCombination has 1 switch, 0→1. The first segment is 239–599 frames; the 006 glasses sequence is an exception with 3 switches.
- slowBlinkWithNodding and yawning have 1–9 switches, with segments of 10–1534 frames.
- In drowsy-scenario videos, frames before position 300 are 10.1% positive and frames from 300 on are 89.3% positive.

AUROC of label shortcuts (none of these are allowed as inputs):

| Shortcut | AUROC |
|---|---|
| Sequence-mean label used as a score | 0.909 |
| Scenario prior P(y \| scenario) | 0.879 |
| Scenario prior + position ≥300 | 0.952 |

At the sequence level, −mean EAR separates mostly-drowsy from mostly-alert sequences with AUROC 0.586 (27 sequences). — [probes/dms01_probes.out](probes/dms01_probes.out)

Implicit position leak:
- A model given only frame position (forbidden) scores pooled AUROC 0.634.
- Adding position to the rich features moves pooled AUROC from 0.791 to 0.806.
- Causal rolling windows with `min_periods=1` already encode warm-up partly, because window fill grows over the first 30–60 s. Steady-state AUROC (frames ≥60 s into the sequence) is 0.883 for the rich model.

— [probes/dms01_probes.out](probes/dms01_probes.out)

Warm-up check: within-sequence AUROC on frames ≥30 s, for the 7 sequences that are still mixed:

| Model | Median | Mean | Per sequence (001gl-nod, 001gl-yawn, 001no-nod, 002no-yawn, 005gl-yawn, 005no-yawn, 006gl-sleepy) |
|---|---|---|---|
| Rich raw + self-calibration | 0.600 | 0.548 | .63, .11, .90, .71, .45, .42, .60 |
| Oracle-z | 0.686 | 0.643 | — |

When the first 30 s are included, the median within-sequence AUROC is 0.875. **That number is mostly the warm-up artefact.** Pooled AUROC on frames ≥30 s is 0.797, so the discrimination is between sequences. — [probes/dms01_followup.out](probes/dms01_followup.out)

Personalised bounds (probe 3):

| Setup | Pooled AUROC | Per-driver AUROC (001/002/005/006) | Notes |
|---|---|---|---|
| Within-driver-only leave-one-sequence-out | 0.527 | .748/.433/.432/.436 | Fails because the held-out sequence shifts in offset; training has too few sequences per driver |
| Leave-one-sequence-out with all drivers + own other sequences | 0.749 | .890/.567/.726/.830 | No better than LODO |
| Optimistic within-driver blocked 5-fold (60 s blocks across all of that driver's sequences) | — | 0.897/0.878/0.805/0.708 | Macro-F1 0.84/0.78/0.76/0.65 |
| Same, pooled across drivers | 0.826 | 0.878/0.737/0.880/0.801 | Macro-F1 0.777 |

— [probes/dms01_probes.out](probes/dms01_probes.out), [probes/dms01_followup.out](probes/dms01_followup.out)

EAR-invisible scenarios (probe 4), using pooled LODO predictions of the rich raw + self-calibration model:

| Scenario | AUROC vs nonsleepy | AUROC within scenario |
|---|---|---|
| sleepyCombination | 0.857 | 0.892 |
| slowBlinkWithNodding | 0.757 | 0.775 |
| yawning | 0.708 | 0.656 |

The oracle-z model gives 0.78/0.80, 0.73/0.67 and 0.76/0.69 for the same three rows.

Yawning sequences are the worst. Their within-sequence AUROC ranges from 0.42 to 0.94 and goes as low as 0.11 after warm-up for 001_glasses_yawning. This is consistent with yawning and nodding being largely invisible to EAR. — [probes/dms01_probes.out](probes/dms01_probes.out)

### Inferences
- **Hard ceilings for DMS-01:**
  1. Labels are scenario and segment annotations, not eye-state, so part of the drowsy label (yawning, nodding) is EAR-invisible.
  2. There are only 4 drivers and 27 sequences, so worst-driver estimates rest on 3–8 sequences. Driver 006 has 3, and per-driver AUROC moves by about ±0.1 between methods.
  3. Sequence-level offsets (glasses, lighting) dominate.
- Expected attainable LODO: pooled AUROC 0.80–0.83 and macro-F1 0.72–0.76, against a current 0.79 / 0.72.
- The worst-driver score (about 0.70) is where any competition ranking will be decided, and it is noisy.
- Any rule-compliant system that uses warm-up-sensitive windows gets a free boost from the "sleepy video starts alert" structure. Organisers may or may not have designed the test split to remove it.

### Gaps
- Whether the hidden test set has the same "alert start" structure is unknown.
- Frame rate was assumed to be 30 fps; it was not verified.

## Q3. DMS-02: how good is a rich causal window model, and how much do the labels depend on camera-only information (probes 1 and 2)?

### Takeaway
Rich windows (jerk, range, quantiles, zero-crossings, 2nd-difference energy, 10/30/60/120 s) give macro-F1 of 0.46 (A), 0.50 (B) and 0.51 (C), which is **not better** than the old mean/std 10 + 60 s features (0.53).

Drowsy recall is about 0–0.1 with hard labels. Adding the lane-camera columns lifts macro-F1 from 0.51 to 0.64 and drowsy recall from 0.02 to 0.28. A large part of the "drowsy" label is therefore camera (lane-keeping) information that the allowed inputs lack.

### Cited Findings
Data: 30,929 s, 6 drivers, 40 trips (7 per driver, D6 has 5). Hard-label shares: normal 74%, drowsy 9.6%, aggressive 16.4%. — [probes/dms02_common.py](probes/dms02_common.py)

LODO with LightGBM, `class_weight='balanced'`, hard labels:

| Config | Pooled macro-F1 | Balanced acc | Drowsy recall | Aggressive recall | Per-driver macro-F1 D1–D6 | Worst |
|---|---|---|---|---|---|---|
| A, speed only (39 feats) | 0.459 | 0.464 | 0.082 | 0.501 | .39 .46 .46 .40 .52 .46 | 0.390 |
| B, speed + accel raw/KF (273) | 0.502 | 0.507 | 0.054 | 0.583 | .44 .50 .55 .48 .47 .48 | 0.438 |
| C, all allowed (429) | 0.512 | 0.523 | 0.019 | 0.636 | .47 .57 .52 .50 .47 .48 | 0.469 |
| C, mean/std 10 + 60 s only | 0.533 | 0.526 | 0.116 | 0.575 | .44 .57 .55 .54 .48 .57 | 0.438 |
| C + 300 s + trip-so-far expanding stats | 0.522 | 0.532 | 0.014 | 0.656 | .46 .56 .52 .54 .47 .51 | 0.462 |
| C + 300 s windows only | 0.510 | 0.519 | 0.017 | 0.625 | — | 0.455 |

— [probes/dms02_p1.out, dms02_p1b.out](probes/dms02_probes.py)

Diagnostic with lane columns (not allowed in the competition):

| Setup | Pooled macro-F1 | Balanced acc | Drowsy recall | Per-driver drowsy recall D1–D6 | Worst macro-F1 |
|---|---|---|---|---|---|
| C + lane (X, Phi, W, state, distance and TTC to vehicle ahead) | **0.639** | 0.612 | 0.282 | .06 .35 .41 .41 .03 .34 | 0.535 |
| Lane only | 0.566 | — | 0.297 | — | — |
| C + lane X/Phi only | 0.618 | — | 0.319 | — | — |

— [probes/dms02_p2.out](probes/dms02_probes.py)

### Inferences
- The drowsy class is mostly defined by lane-keeping behaviour seen by the camera. That fits the label source: UAH/DriveSafe drowsy scores are lane-drift based.
- With the allowed IMU and GPS signals at 1 Hz, drowsy is nearly unobservable under hard-label training. Feature richness does not fix this: more windows add nothing, and the differences of about 0.02 are within noise.
- Aggressive is the only learnable minority class. Aggressive recall is 0.5–0.65.

### Gaps
- No sequence model (TCN/GRU) was tried.
- No group-wise feature selection was done.

## Q4. DMS-02: label dynamics, trip-level structure, and soft vs hard labels (probes 3, 4 and 5)

### Takeaway
The ratios are a **smooth windowed score (memory about 30–60 s), not cumulative**. Autocorrelation is 0.86 at 10 s, 0.51 at 30 s and 0.04 at 60 s. Ratios start at [1, 0, 0] at trip start.

Trips follow a scripted design per driver: t0–t2 normal, t3/t5 aggressive (motorway/primary), t4/t6 drowsy. **Trip identity is very informative:**
- A trip-level classifier on whole-trip aggregates recovers this "behaviour" label under LODO with macro-F1 0.77 (config C).
- Even in drowsy trips, only 15–50% of seconds have a drowsy argmax, so the trip majority is "normal" in 31/40 trips. Drowsy is the majority in 1/40.

**Soft-label training is the biggest single lever found.** Replicated rows weighted by ratio raise macro-F1 from 0.51 to 0.57 and balanced accuracy from 0.52 to 0.69, with drowsy recall going from 0.02 to 0.56.

### Cited Findings
Label dynamics:
- Mean |Δratio| per second: normal 0.0072, drowsy 0.0041, aggressive 0.0040.
- 242 label switches over 40 trips. Hard-label segments: median 56 s, p10 3 s, p90 289 s.
- First 60 s of each trip: 84.8% labelled normal. First-5% normal share is 0.876, against about 0.70–0.76 later.
- Correlation of the drowsy ratio with trip progress is 0.077, so there is no cumulative drift.
- Knowing the label from 10 s earlier gives macro-F1 0.894.
- Only 5.5% of seconds have a top-2 ratio gap below 0.1.

— [probes/dms02_labels_trips.out](probes/dms02_labels_trips.out)

Trip-level structure (40 trips):
- Majority classes: normal 31, aggressive 8, drowsy 1.
- Behaviour proxy (aggressive if >30% aggressive seconds, drowsy if >10% drowsy seconds): normal 18, drowsy 12, aggressive 10. This proxy matches trip index t3/t5 = aggressive and t4/t6 = drowsy for D1–D5. — [probes/dms02_labels_trips.out](probes/dms02_labels_trips.out)

Trip-level LODO on whole-trip aggregates (mean, std, q05, q95, jerk std, mean |jerk| per signal):

| Target | Config | Model | Accuracy | Macro-F1 | Drowsy recall | Aggressive recall |
|---|---|---|---|---|---|---|
| Behaviour proxy | A | logreg | 0.50 | 0.52 | — | — |
| Behaviour proxy | B | logreg | 0.70 | 0.70 | — | — |
| Behaviour proxy | C | logreg | 0.775 | **0.773** | 0.75 | 0.80 |
| Behaviour proxy | C | RF | — | 0.728 | — | — |
| Trip majority | C | RF | 0.825 | 0.539 | 0 (only 1 drowsy trip) | 0.88 |

— [probes/dms02_labels_trips.out](probes/dms02_labels_trips.out)

Trip majority as a per-second predictor:
- An oracle that predicts the trip majority for every second scores macro-F1 0.624 against the frame labels, with drowsy recall 0.17.
- A frame model trained on trip-majority targets scores macro-F1 0.521 against frame labels, and 0.477 against trip-majority targets.
- So predicting the trip majority is *not* easier in a useful way.

— [probes/dms02_p3.out](probes/dms02_probes.py)

Personalised ceiling, leave-one-trip-out (other trips of the same driver are in training), config C, hard labels: macro-F1 0.506, drowsy recall 0.024. This is the **same as LODO**, so driver identity is not the bottleneck. Information and labels are. — [probes/dms02_p3.out](probes/dms02_probes.py)

Soft vs hard labels (probe 5), config C, LODO:

| Method | Macro-F1 | Balanced acc | Drowsy recall | Aggressive recall | Per-driver macro-F1 D1–D6 | Worst | Per-driver drowsy recall |
|---|---|---|---|---|---|---|---|
| Hard argmax, balanced weights | 0.512 | 0.523 | 0.019 | 0.636 | — | — | — |
| 3 LightGBM regressors on the ratios, prior-scaled argmax | 0.517 | 0.689 | 0.671 | 0.936 | — | 0.395 | — |
| **Soft targets via 3× replicated rows weighted by ratio (class-mass balanced)** | **0.566** | 0.687 | 0.563 | 0.905 | .44 .53 .60 .63 .51 .58 | — | .38 .48 .91 .50 .04 .78 |

The high-recall soft models over-predict the minority classes, so the decision rule now limits macro-F1. — [probes/dms02_p5.out](probes/dms02_probes.py)

### Inferences
- Because ratios are smooth over about 30–60 s windows, the label is learnable in timing. The bottleneck is *content*, the camera-derived drowsy evidence, not label noise. Hard argmax labels throw away the graded information. The 5.5% near-tie rate shows the boundary noise is small.
- The trip-level result (macro-F1 0.77 on scripted behaviour with only 40 trips) shows the inputs *do* carry a behaviour signature at trip scale. Turning that into per-second labels is limited, because drowsy seconds are a minority even within drowsy trips.
- Trip index or ordering inside the driver file is a strong shortcut (t3/t5 aggressive, t4/t6 drowsy). It is forbidden as an input but may exist implicitly in a test split.
- **Realistic DMS-02 LODO ceiling with allowed inputs:** macro-F1 about 0.57–0.62, using soft targets plus a tuned decision rule, against 0.51–0.53 for hard baselines. The lane diagnostic (0.64) is roughly an upper bound on what better models could reach without camera data.

### Gaps
- **Not run (stopped at the coordinator's request):** decision-rule tuning on LODO probabilities, i.e. class weights chosen on the other drivers' out-of-fold predictions, for configurations A/B/C soft and C hard. The script is written but was not executed: `probes/dms02_decision.py`. This is the most promising untested lever: soft models reach balanced accuracy 0.69 but lose macro-F1 through over-prediction.
- Soft labels were not tested for configurations A and B.
- No sequence models were tried.

## Overall comparison and headroom

### Takeaway
**DMS-01:**
- A rich causal model already gets close to the empirical ceilings: LODO pooled AUROC 0.79, against about 0.83 for the optimistic personalised ceiling and 0.80 for frames after the first 30 s. Macro-F1 is 0.72.
- Headroom is about +0.02–0.04 AUROC.
- What remains is dominated by label structure (scenario and position) and EAR-invisible yawning and nodding.
- Worst-driver variance with 4 drivers is high (±0.1).

**DMS-02:**
- The baseline is low (macro-F1 0.51–0.53) but has demonstrable levers. Soft targets give +0.05 now (0.566), and decision tuning probably adds more.
- The input information ceiling is visible: camera lane data adds +0.13.
- Expected best is about 0.58–0.62 macro-F1. Drowsy recall stays the weak, highly driver-dependent class: D5 drowsy recall is about 0.04 in every setup.

**Relative headroom:**
- DMS-02 has more *relative* headroom over a naive baseline: about +0.05–0.10 macro-F1 is reachable with cheap changes.
- DMS-01 has higher absolute scores but is near its ceiling.

### Cited Findings
- Every number above comes from `probes/*.out`, produced by `dms01_probes.py`, `dms01_followup.py`, `dms02_probes.py` (argument p1/p1b/p2/p3/p5) and `dms02_labels_trips.py`.

### Inferences
- **Choose DMS-01** if the competition rewards absolute AUROC or F1 and a solid score with low effort. The risk is that the ranking is decided by noise across 4 drivers.
- **Choose DMS-02** if the ranking rewards improvement over the published baseline or allows creative label handling: soft targets, decision tuning, and trip-context models. The hard ceiling there is missing camera information for drowsy.

### Gaps
- The competition's scoring metric and the test split protocol were not checked against these LODO assumptions.
