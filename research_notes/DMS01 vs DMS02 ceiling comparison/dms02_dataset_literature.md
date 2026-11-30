# DMS-02 dataset (UAH-DriveSet / geraldowibowo merged CSVs): provenance, label mechanics, published results, pitfalls, realistic ceiling

Notes for the report writer. "Local analysis" means analysis I ran on the read-only local copy `/run/media/mahdi/dev/kitonext/data/dms02/D{1..6}_merged.csv` (byte-identical sizes to the GitHub files). Scripts are in my scratchpad and are not part of the deliverable. Local numbers are my own computations, not published results.

## Q1. UAH-DriveSet original design, and how the DriveSafe "ratio" scores are computed

### Takeaway
UAH-DriveSet has 6 drivers and 6 cars. Each driver drove scripted (acted) normal, drowsy and aggressive trips on a ~25 km motorway route and a ~16 km secondary route, for 40 trips in total. The three "Ratio … (base 1)" columns in the merged CSVs come from DriveSafe's SEMANTIC_ONLINE file. Here `normal = clip(1 − drowsy − aggressive, 0, 1)`. The drowsy score is computed only from camera-based lane drifting and lane weaving, which is why IMU-only prediction of the drowsy label has a low ceiling. Local evidence strongly suggests the columns are the "last minute" (sliding 60 s) ratios, not the cumulative "until now" ratios. That makes them a lagging, windowed, heuristic target.

### Cited Findings
- 6 drivers and vehicles; 3 behaviours (normal, drowsy, aggressive); 2 road types (motorway, secondary); "more than 500 minutes"; video recordings included. — [UAH-DriveSet site (archived)](http://web.archive.org/web/2023/http://www.robesafe.uah.es/personal/eduardo.romera/uah-driveset/); [Romera, Bergasa, Arroyo, ITSC 2016](http://www.robesafe.uah.es/personal/eduardo.romera/pdfs/Romera16itsc.pdf)
- Drivers D1–D6: 5 male and 1 female, aged 20–50. Cars: Audi Q5 2014, Mercedes B180 2013, Citroën C4 2015, Kia Picanto 2004, Opel Astra 2007, Citroën C‑Zero 2011 (electric). — [ITSC 2016, Table I](http://www.robesafe.uah.es/personal/eduardo.romera/pdfs/Romera16itsc.pdf)
- Trip protocol: each driver did 3 motorway trips (round trip, ~25 km, one per behaviour) and 4 secondary-road trips (one-way, ~16 km): "departure as normal, return as normal, departure as aggressive and return as drowsy". D6 (electric) did only one normal secondary trip and the drowsy secondary trip "due to problems related to lack of autonomy". That gives 5×7 + 5 = **40 trips**. — [ITSC 2016 §II](http://www.robesafe.uah.es/personal/eduardo.romera/pdfs/Romera16itsc.pdf); 40 trips also stated in [Lee et al. 2026, arXiv 2603.15839](https://arxiv.org/pdf/2603.15839)
- Motorway route: 2–4 lanes per direction, ~120 km/h limit. Secondary route: mostly 1 lane per direction, ~90 km/h limit. Both are near Alcalá de Henares, Madrid. — [ITSC 2016](http://www.robesafe.uah.es/personal/eduardo.romera/pdfs/Romera16itsc.pdf)
- Behaviour instructions (acted): for drowsy, "simulate slight sleepiness, which normally results in sporadic unawareness of the road scene". For aggressive, "push to the limit his aggressiveness (without putting the vehicle at risk)". For normal, drive as usual. No other instructions were given, and a co-pilot intervened only in cases of extreme risk. — [ITSC 2016 §II](http://www.robesafe.uah.es/personal/eduardo.romera/pdfs/Romera16itsc.pdf)
- Sensor rates:
  - RAW_GPS at 1 Hz.
  - RAW_ACCELEROMETERS at 10 Hz, reduced from the phone's 100 Hz by taking the mean of every 10 samples. Y is the lateral axis and Z the longitudinal axis (positive means acceleration), aligned by DriveSafe calibration. Kalman-filtered versions are also logged.
  - PROC_LANE_DETECTION at ~30 Hz (variable).
  - PROC_VEHICLE_DETECTION at ~10 Hz.
  - OSM at ~1 Hz.
  - The accelerometer "system activated" flag is 1 when speed > 50 km/h, and inertial events are not saved below 50 km/h.

  — [ITSC 2016 §III](http://www.robesafe.uah.es/personal/eduardo.romera/pdfs/Romera16itsc.pdf)
- DriveSafe scores 7 manoeuvres (accelerations, brakings, turnings, lane-weaving, lane-drifting, overspeeding, car-following) and rates 3 behaviour models (normal, drowsy, aggressive), using the IMU, GPS, rear camera and OpenStreetMap. — [UAH-DriveSet site](http://web.archive.org/web/2023/http://www.robesafe.uah.es/personal/eduardo.romera/uah-driveset/)
- SEMANTIC_ONLINE "contains the real-time sequence of maneuvers and behavior scores estimated during the route, as shown to the user in DriveSafe". The ratios are "inferred from the mid-level semantic maneuvers and other variables" using a heuristic pattern (the exact formula is not published). "Normal state is the lack of the other two states, so it is high if no drowsiness or aggressiveness is detected, and 0 if the sum of these two surpasses 10." — [ITSC 2016 §III-D, §IV](http://www.robesafe.uah.es/personal/eduardo.romera/pdfs/Romera16itsc.pdf)
- Layout of SEMANTIC_ONLINE columns, from the official reader tool:
  - Columns 3–10 are "Until now" scores (total, accel, braking, turning, weaving, drifting, overspeed, car-follow) and columns 11–13 are "Until now" ratios (normal, drowsy, aggressive). The tooltip reads "Scores obtained in the whole route until the current time".
  - Columns 15–22 and 23–25 are the same quantities for "Last minute", with the tooltip "Scores obtained only during the last minute of the route".

  — [Eromera/uah_driveset_reader, driveset_reader.py](https://github.com/Eromera/uah_driveset_reader/blob/master/driveset_reader.py)
- How the drowsy score is computed in DriveSafe:
  - "Drowsiness is evaluated through the detection of lane drifting and weaving events" from the rear camera.
  - Lane drifting uses Lanex, the fraction of time spent outside a 1.2 m virtual lane, "calculated by applying windowing techniques over the lateral position of the vehicle (x0) during 60 s".
  - Lane weaving is a lane change without the turn indicator, detected through the microphone.
  - The score is "Drowsiness is evaluated with only one indicator that takes into account the mean and the standard deviation of Lane Drifting … and Lane Weaving … signals each second".
  - Distraction/aggressive-type events come from IMU thresholds of 0.1/0.2/0.4 g on longitudinal acceleration and on lateral acceleration with curvature compensation (a'y = ay − v·ω).

  — [Bergasa et al., DriveSafe, IEEE IV 2014](http://www.robesafe.uah.es/personal/roberto.arroyo/docs/Bergasa14iv.pdf)
- In ITSC 2016 the lane-weaving and lane-drifting scores are "generally lower on the drowsy routes". Overspeeding and car-following (vehicle detection from the camera plus OSM speed limits) are "generally lower on the aggressive routes". — [ITSC 2016 §IV](http://www.robesafe.uah.es/personal/eduardo.romera/pdfs/Romera16itsc.pdf)
- At trip level, DriveSafe's final ratios matched the scripted behaviour on 100% of secondary-road trips and on 78% of motorway trips. The misses were mainly aggressive-motorway trips (e.g. D6 got 4.8 normal vs 4.6 aggressive), because "the concept of aggressiveness is very subjective" and some drivers showed aggression only through overspeeding. — [ITSC 2016 §IV](http://www.robesafe.uah.es/personal/eduardo.romera/pdfs/Romera16itsc.pdf)
- geraldowibowo's loader reads SEMANTIC_ONLINE with `pd.read_csv(..., sep=" ").iloc[:,-5:-2]` and renames the columns "Ratio normal/drowsy/aggressive (base 1)". It then attaches them to the 1 Hz GPS rows with `merge_asof(..., direction="nearest")`. — [geraldowibowo/Driver_Behavior, "Loading UAH Driveset.ipynb"](https://github.com/geraldowibowo/Driver_Behavior/blob/main/Loading%20UAH%20Driveset.ipynb)
- Local analysis of the merged CSVs:
  - `normal == clip(1 − drowsy − aggressive, 0, 1)` within 0.01 holds on **100%** of 30,929 rows, so the three columns are internally consistent. Sums above 1 (up to ~1.37) occur only when drowsy + aggressive > 1, which forces normal to 0 (425 rows have normal = 0), or through rounding. 98.7% of rows sum to 1 ± 0.005.
  - Drowsy ratio maximum is 0.764 and aggressive maximum is 0.938.
  - The ratios start near [1, 0, 0] at the beginning of each trip.
  - Within-trip autocorrelation of the drowsy ratio: median 0.85 at lag 10 s, **0.05 at lag 60 s** and −0.08 at lag 120 s.
  - Mean per-second change is about the same early in a trip (0.018) and late in it (0.014). A cumulative "until now" score would settle down over the trip.
  - End-of-trip values do not match the paper's final trip ratios. For example, D1 normal-motorway ends at [0.41, 0.44, 0.15], while ITSC Table II gives a final 6.8 / 1.4 / 1.8 (base 10).

  Together these strongly indicate the columns are the **"Last minute" (60 s window) ratios** (cols 23–25), not the cumulative ones. *(Inference from local data plus the reader layout. The SEMANTIC_ONLINE README with the exact column spec was not retrievable.)*

### Inferences
- **The drowsy label is mostly a camera quantity.** It is a heuristic of 60 s lane-drifting (Lanex from camera lateral position) and lane-weaving (camera plus blinker audio) statistics. IMU signals see lane drift only indirectly, through small lateral accelerations, yaw and course changes, and at 1 Hz point samples these are largely buried in noise. Expect a low ceiling for drowsy recall and drowsy F1 under the allowed inputs.
- The aggressive label is partly IMU-driven (accel, brake and turn events) and partly camera/OSM-driven (overspeeding against the OSM speed limit, tailgating from vehicle detection). Speed relative to the limit is only partly recoverable without OSM.
- A 60 s window means each label reflects up to ~60 s of past behaviour (lag and smoothing). Features should be causal windows of ≥60 s, and labels near behaviour onsets are uncertain.
- The labels have only 2 degrees of freedom (normal is derived), and normal is a residual class. The argmax rule gives drowsy only when d > n, i.e. roughly d > (1 − a)/2. So a hard drowsy label needs a drowsy ratio of about 0.4–0.5, which is rare: in local data only 9% of seconds are drowsy.

### Gaps
- The README in the full UAH-DriveSet ZIP (exact SEMANTIC_ONLINE columns, ratio formula, window and decay) could not be fetched: the robesafe.uah.es site was unreachable live and the download sits behind a licence form. Whether `iloc[:,-5:-2]` lands exactly on cols 23–25 depends on trailing-delimiter columns in the raw file. The internal-consistency check (normal = 1 − d − a) suggests the three columns come from the same block, and the autocorrelation suggests it is the last-minute block, but this is not proven from the spec.
- The exact heuristic mapping from manoeuvre scores to behaviour ratios is not published ("obtained in a heuristic way").

## Q2. What geraldowibowo's notebooks did (merging, trimming, labels) and their results

### Takeaway
The repo is an undergraduate final-year project. It merges per-trip raw files by nearest timestamp onto the 1 Hz GPS grid and concatenates each driver's trips in a fixed order. The models were trained on **scripted trip labels**, not on the ratio columns, using random 80/20 row splits with latitude/longitude and other leaky columns as inputs. The reported ~88–90% accuracies are therefore heavily leaked and not comparable to DMS-02.

### Cited Findings
- Repo contents: 6 merged CSVs, 3 "Loading UAH Driveset" notebooks (v1; v2 "changed output"; v3 "TRIMMED COLUMNS"), and model notebooks (CNN, LSTM, RNN, MLP, Ensemble). — [GitHub contents API](https://api.github.com/repos/geraldowibowo/Driver_Behavior/contents)
- How the merge works:
  - For each trip it reads RAW_GPS (1 Hz), RAW_ACCELEROMETERS, PROC_LANE_DETECTION, PROC_VEHICLE_DETECTION, PROC_OPENSTREETMAP_DATA and SEMANTIC_ONLINE (v1 only).
  - These are chained with `pd.merge_asof(on='Timestamp (seconds)', direction="nearest")` onto the GPS rows. The 10 Hz IMU and ~30 Hz lane data are therefore **point-sampled (nearest sample), not averaged**, to 1 Hz.
  - Files are read with `pd.read_csv(sep=" ")` and the default `header=0`, which consumes the first data line of each raw file as a header. Trailing columns are dropped with `.iloc[:,0:-4]` (GPS) and `.iloc[:,0:-1]`.

  — [Loading UAH Driveset.ipynb](https://github.com/geraldowibowo/Driver_Behavior/blob/main/Loading%20UAH%20Driveset.ipynb)
- Concatenation order per driver: NORMAL1_SECONDARY, NORMAL2_SECONDARY, NORMAL_MOTORWAY, AGGRESSIVE_MOTORWAY, DROWSY_MOTORWAY, AGGRESSIVE_SECONDARY, DROWSY_SECONDARY. For D6 the order is NORMAL_SECONDARY, NORMAL_MOTORWAY, AGGRESSIVE_MOTORWAY, DROWSY_MOTORWAY, DROWSY_SECONDARY. The printed shapes are D1 4799, D2 5267, D3 5399, D4 5648, D5 5292 and D6 4524 rows, which sum to **30,929**. That exactly matches the DMS-02 row count. — [Loading UAH Driveset version 2 (changed output).ipynb](https://github.com/geraldowibowo/Driver_Behavior/blob/main/Loading%20UAH%20Driveset%20version%202%20(changed%20output).ipynb)
- In v2 and v3 the SEMANTIC_ONLINE merge is commented out, and a `Behavior` column is set from the folder name (NORMAL/DROWSY/AGGRESSIVE) for every row. The `to_csv` lines are commented out. The committed CSVs contain the ratio columns and no `Behavior` column, so they come from the v1 path. — same notebooks
- Model notebooks:
  - They load `input2.csv` and `output2.csv` (30,929 × 34 features), with the target being the scripted `Behavior` string mapped to one-hot.
  - They MinMax-scale the full dataset before splitting.
  - They use `train_test_split(test_size=0.2, random_state=4)` on individual 1 Hz rows.
  - Reported test accuracy: CNN 88.6%, MLP 90.4%, stacked LSTM (sequence length 1) 90.3%. Windowed variants (100-row chunks, 290 or 58 test samples) give only 39.7% (MLP) and 41.4% (LSTM).

  — [CNN notebook](https://github.com/geraldowibowo/Driver_Behavior/blob/main/CNN%20for%20cleaned%20UAH%20DriveSet.ipynb), [Neural Network notebook](https://github.com/geraldowibowo/Driver_Behavior/blob/main/Neural%20Network%20for%20cleaned%20UAH%20DriveSet.ipynb), [LSTM notebook](https://github.com/geraldowibowo/Driver_Behavior/blob/main/LSTM%20for%20UAH%20DriveSet%20(using%20cleaned%20data).ipynb), [RNN notebook](https://github.com/geraldowibowo/Driver_Behavior/blob/main/RNN%20for%20cleaned%20UAH%20DriveSet.ipynb)
- Licence: the UAH-DriveSet licence requires "That you do not distribute this dataset or modified versions", with derivative works allowed only as abstract representations. — [UAH-DriveSet site, licence](http://web.archive.org/web/2023/http://www.robesafe.uah.es/personal/eduardo.romera/uah-driveset/)

### Inferences
- **The ~90% figures come from leakage.** The splits are random per-second rows from the same trips. The 34 inputs include latitude/longitude and the OSM query lat/lon (which identify route position), and neighbouring seconds are near-duplicates. When the leakage is reduced by windowing, accuracy falls to ~40%, near chance for 3 classes.
- **The trip order in the files is a hidden label key.** Row-index resets give 40 trip segments, and the k‑th segment of each file has a fixed scripted behaviour and road type. A model or feature that uses trip position, trip length or within-file order would leak the scripted label, which correlates strongly with the ratio labels (Q4). DMS-02 forbids file name and driver ID; trip ordinal should be treated as equally forbidden.
- The DMS-02 files may be a licence-noncompliant redistribution of UAH-DriveSet. This is a provenance and caveat point only; I am not making a legal judgement.
- The 1 Hz nearest-sample IMU columns are aliased snapshots of 10 Hz means. Jerk, vibration and short brake/turn peaks (sub-second) are largely lost. This caps feature engineering for configuration B/C relative to the original 10 Hz data.

### Gaps
- No README or written report in the repo states the intended labels for the merged CSVs. That the ratio columns are the "last-minute" block is inferred (see Q1).

## Q3. Published results on UAH-DriveSet (subject independence, inputs, accuracies, leakage)

### Takeaway
Almost all headline results (80–99.6%) use scripted trip labels with random window or row splits that mix seconds from the same trip and driver across train and test. I found no published three-class leave-one-driver-out (LODO) result. The few cross-driver results are trip-level, binary, or single-held-out-driver, and they show that drowsy is the hardest class. No published work predicts the per-second DriveSafe ratio labels from IMU only.

### Cited Findings
- **Khodairy & Abosamra, IEEE Access 2021** (stacked LSTM on oversampled smartphone signals): F1 99.49% (3-class) and 99.34% (binary). I could not verify the split protocol from the full text. An independent re-implementation of their stacked LSTM on a random stratified 80/20 split of 64-step windows (6 IMU channels) got only acc/F1 0.78. — [search summary/abstract citation](https://openaccess.library.uitm.edu.my/Record/doaj-fc4cce54a4fe4e019b9807716773eaec); re-implementation in [Bandyopadhyay et al., arXiv 2205.07870, Table 4](https://arxiv.org/pdf/2205.07870)
- **Bandyopadhyay et al. (TCS), arXiv 2205.07870, 2022**: IMU only (AccX/Y/Z, roll, pitch, yaw), 64-timestep windows with 50% overlap, scripted labels, and a "random splitting technique … 80% and 20% … stratified … based on the combination of driver information, and driving behavior". This is not subject-independent: overlapping windows from the same trip appear in both train and test. MLSTM-FCN benchmark 0.82 acc/F1, their method 0.87/0.86; stacked LSTM 0.78 → 0.80. — [arXiv 2205.07870](https://arxiv.org/pdf/2205.07870)
- **Talebloo, Mohammed, Far, arXiv 2111.04794**: binary normal vs aggressive from GPS, 120 s windows, LSTM/GRU with 99.6% accuracy (3 min) and 98.4%. Split: "we split our dataset into the specified window size first, then mixed the data and utilized a percentage of batches for testing". This is explicitly within-trip random, i.e. leaky. They also say "The most challenging aspect of the dataset is labelling an entire route with a single style of driving". — [arXiv 2111.04794](https://arxiv.org/pdf/2111.04794)
- **Escaño et al., arXiv 2501.11338** (neurofuzzy soft-sensor + PCA): trained on D1, cross-validated on D2, tested on D3–D6 (subject-independent per driver). Standard Matlab classifiers: best Weighted KNN at 63.9% accuracy with road max-speed and 53.8% without it. Max speed (from OSM) is a road-type and context proxy. — [arXiv 2501.11338](https://arxiv.org/pdf/2501.11338)
- **TripMD (arXiv 2007.03727)**: uses Kalman-filtered lateral and longitudinal acceleration (10 Hz downsampled to 5 Hz) with motif discovery and DTW-SOM. Leaving one driver out (7 trips), it got trip-level behaviour correct for 6/7 trips. The miss was the **drowsy secondary-road trip**, and it was "not strong at identifying the trips with the normal behaviors and the drowsy trip on the secondary road". — [arXiv 2007.03727](https://arxiv.org/pdf/2007.03727)
- **Lee, Badescu, Lin, arXiv 2603.15839 (2026)**: uses only longitudinal acceleration at 10 Hz, 40 trips, and a trip-level binary task (normal vs risky = aggressive + drowsy). Balanced accuracy under LODO is 0.760 (models A/B) and 0.913 (model C, severity-weighted). They note that an earlier anomaly-index approach "seems less successful in capturing drowsy or inattentive behavior". — [arXiv 2603.15839](https://arxiv.org/pdf/2603.15839)
- **Tsoutsanis, Ziakopoulos, Yannis (NTUA/OSeven)**: binary aggressive vs normal (4 classes as behaviour × road), 30 s rolling windows that each "inherits the ground-truth label of its parent driving session". Sensors are upsampled to 10 Hz, and there is an optional ViT on video frames. Multimodal (with video) performs best. The split is not clearly subject-independent in the excerpt I read. — [NTUA paper PDF](https://www.nrso.ntua.gr/geyannis/wp-content/uploads/geyannis-pc641.pdf)
- **Saleh, Hossny, Nahavandi, ITSC 2017**: stacked LSTM for sensor-fusion behaviour classification on UAH-DriveSet. Full text not public, and I could not verify its numbers or split. — [Deakin repository record](https://deakin.figshare.com/articles/conference_contribution/Driving_behavior_classification_based_on_sensor_data_fusion_using_LSTM_recurrent_neural_networks/20600301)
- A secondary-roads ML study (MDPI Technologies 14(9):524) reports per-class F1 such as normal 0.36 / aggressive 0.80 / drowsy 0.63 in one configuration and 0.67 / 0.83 / 0.56 in another. Page access was blocked (403), so I could not check the split or inputs; treat these as unverified search snippets. — [MDPI Technologies 14/9/524](https://www.mdpi.com/2227-7080/14/9/524)
- Ben Brahim et al. (arXiv 2202.01893) point to UAH-DriveSet as the dominant dataset but evaluate on CARLA simulator data (LightGBM macro-F1 88% with a 70/30 split). This is not UAH evidence. — [arXiv 2202.01893](https://arxiv.org/pdf/2202.01893)

### Inferences
- Published UAH numbers are not a usable benchmark for DMS-02, which uses LODO with per-second ratio-argmax labels and IMU+speed only. They differ in labels (scripted trip vs DriveSafe ratio), granularity (trip or window vs second), inputs (often lane, video or OSM), and above all the split.
- The only subject-independent multi-class signal (the neurofuzzy paper) is ~54–64% accuracy at window level on scripted labels, using road max-speed. Trip-level cross-driver identification works well for aggressive and poorly for drowsy, consistent with drowsy being camera/lane-defined.

### Gaps
- I found no published LODO, 3-class, per-second result on the DriveSafe ratio labels, and no paper using the geraldowibowo CSVs. I could not access the full texts of Khodairy 2021, Saleh 2017 or MDPI Applied Sciences 11(22):10562 ("Driver Behavior Classification System Analysis Using Machine Learning Methods"; MDPI returned 403).

## Q4. Known pitfalls, and a bound on realistic DMS-02 performance

### Takeaway
The DMS-02 hard labels are lagging 60 s heuristic scores. They largely follow the scripted trip condition, but with large within-trip disagreement, especially for drowsy: only ~25% of seconds in drowsy-scripted trips carry the drowsy label. Even oracles that know the trip's true dominant label, or the true label 60 s earlier, reach only **macro-F1 ≈ 0.58–0.62**. A local LODO GBM on allowed signals reaches ~0.39 (A), ~0.50 (B) and ~0.53 (C), with drowsy F1 ≈ 0.18–0.19. A realistic ceiling for honest LODO macro-F1 is roughly **0.55–0.60**, and drowsy F1 is unlikely to exceed ~0.3. Any reported value above ~0.65 should be suspected of leakage.

### Cited Findings (local analysis of the DMS-02 files, plus sources)
- **Trip structure.** There are 40 trips: D1–D5 have 7 each and D6 has 5, matching the ITSC protocol ([ITSC 2016](http://www.robesafe.uah.es/personal/eduardo.romera/pdfs/Romera16itsc.pdf)). Trip lengths range from 426 to 1,090 rows (seconds). One trip (D3 normal-motorway) has a 10 s timestamp gap; elsewhere the maximum gap is about 1.1–1.3 s (D6 normal-motorway about 2 s).
- **Scripted condition vs hard ratio label** (mean fraction of seconds per trip, local):

  | Scripted trip | normal | drowsy | aggressive |
  |---|---|---|---|
  | Normal | 0.98 | 0.01 | 0.01 |
  | Drowsy | 0.72 | **0.25** | 0.02 |
  | Aggressive | 0.37 | 0.01 | 0.62 |

  Drowsy-seconds fraction in drowsy trips ranges from 0.15 to 0.50. The drowsy label is the majority only in D3's drowsy-motorway trip (0.50, essentially tied with normal 0.49). Aggressive-seconds fraction in aggressive trips ranges from 0.14 (D1 motorway) to 0.88 (D1 secondary).
- **Road-type confound** (local, using geraldowibowo's folder order for the road labels): 75% of drowsy-labelled seconds are on motorway trips, versus 51% of normal and 55% of aggressive. The drowsy label rate is 12% on motorway vs 5% on secondary. Motorway trips are also faster (mean 99 vs 90 km/h). Mean speed by trip spans 75–120 km/h and depends on driver and vehicle (e.g. D6 electric C‑Zero is the slowest). Speed-only models can learn road type and driver identity rather than behaviour. The ITSC table likewise shows speed differs by behaviour and road (avg 107–120 km/h for aggressive motorway vs 83–99 for drowsy motorway) ([ITSC 2016 Table II](http://www.robesafe.uah.es/personal/eduardo.romera/pdfs/Romera16itsc.pdf)).
- **Oracle ceilings** (local, labels = argmax of the ratios, macro-F1 over all 30,929 s):
  - Scripted trip label used as the prediction: macro-F1 **0.616**, drowsy recall 0.92.
  - Per-trip majority label (oracle): **0.624**.
  - True label lagged by 60 s: **0.578**.

  So a model that perfectly recovered "which trip condition is this" would still score only ~0.62. Beating that needs second-level tracking of a camera-derived score.
- **Local LODO baseline** (HistGradientBoosting, class_weight balanced, causal 60 s rolling mean and std, 6 driver folds):

  | Configuration | macro-F1 | drowsy recall | per-class F1 (N/D/A) |
  |---|---|---|---|
  | A (speed) | 0.390 | 0.30 | 0.63 / 0.18 / 0.36 |
  | B (speed + acc X/Y + filtered Z) | 0.502 | 0.15 | 0.81 / 0.19 / 0.51 |
  | C (all allowed) | 0.529 | 0.13 | 0.85 / 0.19 / 0.55 |
  | C + lane X/Phi (disallowed, for contrast) | 0.533 | 0.17 | 0.84 / 0.24 / 0.51 |
  | Lane only (disallowed) | 0.419 | 0.34 | 0.72 / 0.28 / 0.25 |

  These agree with the user's own 0.42 / 0.52. Adding the 1 Hz point-sampled lane columns barely helps. DriveSafe's drowsy logic used ~30 Hz lane tracking plus blinker audio, which the merged 1 Hz nearest-sample lane column does not reproduce well.
- **Acted drowsiness.** Drivers were told to "simulate slight sleepiness" ([ITSC 2016](http://www.robesafe.uah.es/personal/eduardo.romera/pdfs/Romera16itsc.pdf)). There is no physiological ground truth, and the acted signature is lane drift and weaving, which DriveSafe detects via camera ([Bergasa 2014](http://www.robesafe.uah.es/personal/roberto.arroyo/docs/Bergasa14iv.pdf)).
- **Subjective aggression.** The authors say aggressiveness "is very subjective", and some drivers showed it only through overspeeding. DriveSafe's own trip-level aggressive call missed some motorway trips ([ITSC 2016 §IV](http://www.robesafe.uah.es/personal/eduardo.romera/pdfs/Romera16itsc.pdf)).
- **Below 50 km/h.** DriveSafe is designed for road driving above 50 km/h, and inertial events are not logged below that speed ([ITSC 2016](http://www.robesafe.uah.es/personal/eduardo.romera/pdfs/Romera16itsc.pdf); [Bergasa 2014](http://www.robesafe.uah.es/personal/roberto.arroyo/docs/Bergasa14iv.pdf)). Low-speed seconds carry less label information.
- **Label ties and start-up.** There are 11 exact argmax ties (local), and ratios are initialised near [1, 0, 0] at trip start, so the first ~60 s of every trip are biased toward normal (local observation).

### Inferences
- **Pitfall list for DMS-02:**
  1. Labels are a heuristic proxy that lags behaviour by up to 60 s, not ground truth.
  2. The drowsy label is driven by the camera (lanes), which is disallowed.
  3. Normal is a residual class, and soft labels have only 2 degrees of freedom.
  4. Within-trip label switching is driven by DriveSafe event logic, so per-second "noise" is partly systematic.
  5. Road type confounds both the drowsy label and speed.
  6. Only 6 drivers, each with their own vehicle, so driver, vehicle and phone-mount effects are fully confounded and LODO has 6 folds with high variance.
  7. Very few independent behaviour episodes: 11 drowsy trips and 11 aggressive trips in total.
  8. Trip-order and trip-length leakage in the merged files.
  9. Absolute-position leakage (lat/lon, and the OSM query lat/lon), and the Altitude, Course and OSM max-speed / road-type columns, encode route position and road type. They are not in the allowed list but are present in the files.
  10. The 1 Hz nearest-sample IMU is aliased (no >0.5 Hz content). Frequency-domain features beyond very low frequencies are meaningless, and sharp manoeuvre peaks are often missed.
  11. Header-row loss and nearest-merge artefacts at trip boundaries.
  12. Random-split literature numbers are not comparable.
- **Realistic ceiling.**
  - Configuration C under LODO is plausibly about 0.53–0.60 macro-F1, with aggressive F1 around 0.55–0.65 and normal F1 around 0.85.
  - Drowsy F1 is about 0.2–0.3 and drowsy recall is a direct trade-off against normal precision through thresholding.
  - Configuration A (speed) is about 0.40–0.45, since speed mainly separates aggressive (overspeeding) and road type.
  - Gains should come from trip-context features, causal windows of 60 s or longer, temporal smoothing or HMM decoding matched to the 60 s label window, per-trip normalisation (e.g. speed relative to the trip median, as a proxy for driver and road), cost-sensitive thresholds for drowsy, and soft-label training (KL against the 2-degree-of-freedom ratios).
- Label-noise robustness experiments should treat the ratio labels as structured noise (lag plus heuristic), not as symmetric random flips.

### Gaps
- I did not verify how much the 10 Hz original IMU (not available in DMS-02) would raise the ceiling. TripMD, Lee et al. and Bandyopadhyay used 5–10 Hz data. The oracle and baseline numbers above come from my single quick run (one model family, one feature set, no tuning), so they are indicative bounds, not definitive.
