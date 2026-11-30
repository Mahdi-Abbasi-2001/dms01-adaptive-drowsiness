# DMS-02 methods catalogue: noisy-label, cross-driver, 1 Hz driver-behaviour classification (UAH-DriveSet)

Scope note: Sources marked [verified] were opened or returned with content in this session. Sources marked [canonical, not re-fetched] are well-known papers cited from prior knowledge. Their arXiv IDs are standard, but their contents were not re-read in this session, so the report writer should treat specific numbers from them cautiously. The session hit its tool budget (about 15 calls), so several areas rely on canonical citations. Those areas are flagged under Gaps.

## Q0. Context: what is known about UAH-DriveSet and how hard cross-driver 3-class is

### Takeaway
Published near-99% results on UAH-DriveSet come from setups that mix trips or windows of the same driver, so they are not comparable to strict LODO. The one LODO-style study found (TripMD) correctly identifies all trips of a held-out driver except the drowsy secondary-road trip. Normal and drowsy were nearly tied in its scores. Drowsy vs normal is the structurally hard boundary.

### Cited Findings
- UAH-DriveSet facts: 6 drivers and vehicles, 3 simulated behaviours (normal, drowsy, aggressive), 2 road types (motorway, secondary), more than 500 minutes. It was recorded with the DriveSafe smartphone app, which logs raw data plus processed semantic information and video. Source: Romera, Bergasa & Arroyo, ITSC 2016, DOI 10.1109/ITSC.2016.7795584 — [IEEE](https://ieeexplore.ieee.org/document/7795584); [UAH portal](https://portalcientifico.uah.es/documentos/6276b52c2c3d9944cd36c9c4?lang=en) [verified]
- Reported 3-class F1 of about 99.5% (stacked LSTM sensor fusion) and about 99.3% accuracy (hybrid tabular + image model) on UAH-DriveSet. These setups do not appear to be strict driver-held-out. — [arXiv 2111.04794](https://arxiv.org/pdf/2111.04794) [verified via search snippet]
- TripMD (motif analysis on lateral and longitudinal acceleration, 10 Hz downsampled to 5 Hz, Kalman-filtered and axis-aligned) uses all-but-one driver to score motif clusters, then predicts trip-level behaviour of the held-out driver. Of the test driver's 7 trips, all but one were correct, and the miss was the drowsy secondary-road trip. Normal trips and the drowsy secondary trip "have two predicted behaviors with very close scores". Bootstrapping showed the aggressive trips and the motorway drowsy trip were stable, while the normal-vs-drowsy-secondary scores overlapped. — [TripMD, arXiv 2007.03727](https://arxiv.org/pdf/2007.03727) [verified, full text extracted]
- TripMD cluster analysis found that aggressive trips span more motif clusters with sharp acceleration patterns, and that normal-dominated clusters correspond to "no manoeuvre" or soft brake. — [arXiv 2007.03727](https://arxiv.org/pdf/2007.03727) [verified]
- An unsupervised representation-learning study on UAH-DriveSet argues raw inertial signals (acceleration) are more representative of behaviour than GPS-type signals. — [arXiv 2205.07870](https://arxiv.org/pdf/2205.07870) [verified via search snippet]
- Random splits leak driver identity. LODO enforces driver-level separation, and in random splits train and test "may contain different trajectory samples from the same driver". — [VISTA-DZ, arXiv 2606.29548](https://arxiv.org/pdf/2606.29548) [verified via search snippet]

### Inferences
- A LODO macro-F1 of 0.52 at 1 Hz per-row is consistent with this literature. Aggressive is separable from dynamics. Drowsy vs normal depends on subtle lateral patterns that 1 Hz sampling largely destroys, and the label (DriveSafe ratio argmax) is itself derived by the app's heuristics.
- TripMD succeeded at trip level with motif aggregation over a whole trip. A strong lever is therefore temporal aggregation, using long windows (60–300 s) or trip-level pooling, instead of per-row classification.

### Gaps
- No paper reporting per-driver LODO macro-F1 at 1 Hz on UAH-DriveSet with DriveSafe-ratio labels was found.
- The exact DriveSafe drowsiness and aggressiveness scoring formulas were not retrieved. Romera's thesis and Arroyo's 2016 fuzzy-event thesis at UAH are the place to check. If the "drowsy ratio" is computed largely from lane drifting or weaving (camera-based lane detection in the app), then labels depend on a signal the competition may not provide. That would cap drowsy recall and is a key shortcut-analysis question to verify in the data files (for example, whether lane-detection columns or derived features are present).

## Q1. Learning with noisy labels: which methods work for small tabular or time-series data?

### Takeaway
For GBDT on tabular data the evidence favours early stopping plus mild, conservative noise filtering: confident learning, AUM, or gradient-magnitude detection that drops fewer samples than the estimated noise rate. Deep-net-specific methods (co-teaching, DivideMix) bring little on about 31k highly autocorrelated rows from 6 drivers. Robust losses (GCE, SCE) are cheap to try in a small MLP or 1D-CNN, and a GBDT custom objective is possible.

### Cited Findings
- GBDTs first fit mostly true labels and only gradually fit noisy ones. Test accuracy degrades with more boosting rounds, so early stopping is "important" but "not sufficient alone". Pair (class-dependent) noise hurts more than symmetric noise. — [Eisenbürger et al. 2024, arXiv 2409.08647](https://arxiv.org/html/2409.08647v2) [verified]
- Noisy instances have larger gradients in boosting. GMM-on-gradient-magnitude detection, AUM, and LRT detectors reached about 98.5–99.7% detection accuracy on Adult with pair noise. Removing or relabeling reduced test loss but did not consistently raise accuracy (on Covertype at 30% pair noise, no correction was best). No single method won everywhere, and the authors recommend treating fewer instances than the estimated noise rate. Caveat: one run per experiment and synthetic noise only. — [arXiv 2409.08647](https://arxiv.org/html/2409.08647v2) [verified]
- Bagging is generally more robust than boosting under label noise (Dietterich 2000, cited therein). — [arXiv 2409.08647](https://arxiv.org/html/2409.08647v2) [verified]
- A benchmark of 22 classifiers on 15 tabular datasets with systematic label noise (including GBDT and transformers) found transformer models more robust than boosting to *biased* noise, depending on the setting. — [VLDB vol.19 p670](https://www.vldb.org/pvldb/vol19/p670-jackson.pdf) [verified via search snippet]
- CrowdTeacher adapts co-teaching to small tabular data with sample-specific perturbations. — [arXiv 2103.17144](https://arxiv.org/pdf/2103.17144) [verified via snippet]
- Small-loss criterion theory explains why co-teaching-style selection works. — [arXiv 2106.09291](https://arxiv.org/pdf/2106.09291) [verified via snippet]
- Canonical methods [canonical, not re-fetched]:
  - GCE (Zhang & Sabuncu, NeurIPS 2018), which interpolates MAE and CE with parameter q, typically 0.7 — [arXiv 1805.07836](https://arxiv.org/abs/1805.07836)
  - Symmetric CE (Wang et al., ICCV 2019), CE + reverse CE — [arXiv 1908.06112](https://arxiv.org/abs/1908.06112)
  - Bootstrapping (Reed et al., 2014), with soft or hard bootstrap targets β·y + (1−β)·p — [arXiv 1412.6596](https://arxiv.org/abs/1412.6596)
  - Co-teaching (Han et al., NeurIPS 2018) — [arXiv 1804.06872](https://arxiv.org/abs/1804.06872)
  - DivideMix (Li et al., ICLR 2020), GMM on loss plus MixMatch semi-supervised learning — [arXiv 2002.07394](https://arxiv.org/abs/2002.07394)
  - Confident learning / cleanlab (Northcutt et al., JAIR 2021), out-of-fold probabilities plus per-class thresholds and a joint noise matrix — [arXiv 1911.00068](https://arxiv.org/abs/1911.00068); [cleanlab docs](https://docs.cleanlab.ai)
  - AUM (Pleiss et al., NeurIPS 2020) — [arXiv 2001.10528](https://arxiv.org/abs/2001.10528)
  - Early-learning regularization, ELR (Liu et al., NeurIPS 2020) — [arXiv 2007.00151](https://arxiv.org/abs/2007.00151)
  - Label smoothing helps under label noise (Lukasik et al., ICML 2020) — [arXiv 2003.02819](https://arxiv.org/abs/2003.02819)
  - Survey (Song et al., TNNLS 2022) — [arXiv 2007.08199](https://arxiv.org/abs/2007.08199)

### Inferences
- Recommended CPU recipe in priority order:
  1. GBDT with LODO-tuned early stopping, strong regularization (shallow trees, min_child_samples large, subsample/colsample), plus a bagged ensemble.
  2. cleanlab `find_label_issues` using out-of-fold *grouped-by-driver* probabilities. Use these issues to define "clear" and "ambiguous" subsets, then either down-weight (sample_weight = self-confidence) or drop the top-k where k is below the estimated noise. It is cheap, works with any sklearn-compatible model, and directly answers "separate clear from ambiguous samples".
  3. Train on soft labels: the DriveSafe ratios (see Q2). Under injected symmetric noise on hard labels, soft or smoothed targets are typically more stable.
  4. If there is time, use GCE or SCE in a small PyTorch MLP or TCN head. In LightGBM, a custom multiclass GCE objective requires grad and hess, which is doable but fiddly. An easier route is iterative reweighting by loss (small-loss selection over K rounds).
- Co-teaching and DivideMix are likely poor ROI here. They need many epochs of deep nets, assume i.i.d. samples, and the dominant error source is probably *systematic* (DriveSafe's label heuristic and driver style), not random flips. Small-loss selection may also preferentially discard minority classes (drowsy). Apply selection per class.
- Noise-robustness experiment design: inject symmetric and class-dependent (normal↔drowsy) flips at 10/20/40% on training folds only, keep the test labels fixed, and plot macro-F1 vs noise rate for each method. Class-dependent normal↔drowsy flips are the realistic case.
- Because 1 Hz rows within a trip are strongly autocorrelated, noise filtering should be done on window- or segment-level aggregates, or with trip-grouped CV. Otherwise a mislabeled stretch "supports itself" through neighbours.

### Gaps
- No head-to-head benchmark of GCE, co-teaching and cleanlab on small tabular or sensor time-series data was found. The 2409.08647 paper is the closest and covers GBDT only.

## Q2. Soft vs hard labels: when do soft labels win?

### Takeaway
Soft labels help most when they faithfully encode genuine ambiguity, mainly improving calibration and robustness and sometimes accuracy. When the soft target is a poor or noisy estimate of the true label distribution, hard labels can match or beat them. DriveSafe ratios are model-generated scores, not annotator distributions, so treat them like a teacher's outputs (knowledge distillation) and test empirically.

### Cited Findings
- CIFAR-10H: training on human label distributions instead of hard labels improved loss and accuracy and generalized better out of sample and against adversarial attacks (Peterson et al., ICCV 2019). — [arXiv 1908.07086](https://arxiv.org/pdf/1908.07086) [verified via snippet]
- Soft-label training gave 32% lower KL to human annotations and 61% stronger model-annotation entropy correlation while matching hard-label accuracy. Soft-label models also train longer without overfitting. — [arXiv 2511.14117](https://ar5iv.labs.arxiv.org/html/2511.14117) [verified via snippet]
- "Same Target, Different Basins" (2026) holds the annotator target fixed. With few annotations per example, hard-label delivery beats soft-label training, with larger gains when the sparse target is far from the full distribution. With the full distribution, the two match. — [arXiv 2605.20642](https://arxiv.org/pdf/2605.20642) [verified via snippet]
- Per-annotator soft labels (CIFAR-10S) match CIFAR-10H with about 8.5x fewer annotators. — [arXiv 2207.00810](https://arxiv.org/pdf/2207.00810.pdf) [verified via snippet]
- Knowledge distillation with soft targets (Hinton et al. 2015) [canonical, not re-fetched]. — [arXiv 1503.02531](https://arxiv.org/abs/1503.02531)

### Inferences
- Practical soft-label training on CPU:
  - (a) LightGBM/XGBoost with `objective='cross_entropy'` per class is a one-vs-rest regression on probabilities. Alternatively, sample duplication: replicate each row 3× with label k and weight = ratio_k. That is exact soft-CE for any multiclass learner with sample weights, and it is the simplest robust trick.
  - (b) An MLP or TCN with KL loss to the ratio vector, optionally temperature-sharpened.
- Expect soft labels to help calibration, reliability of the "uncertain" state and noise robustness more than raw macro-F1. Argmax of ratios loses the margin information that defines "clear vs ambiguous". The ratio margin (top1 − top2) or entropy is itself a free "label-confidence" signal for sample weighting and curriculum.
- Check whether the ratios are temporally smoothed (cumulative per trip). If so, they lag behaviour, and early-trip rows are noisier. Per-row labels may then be closer to trip-level labels than they look.

### Gaps
- No study using DriveSafe ratio scores as soft targets was found.

## Q3. Cross-subject (driver-independent) generalization

### Takeaway
The best large-scale evidence (410k HAR experiments) says DG objectives such as CORAL, GroupDRO, IRM, Fish and Fishr rarely beat well-tuned ERM consistently. Gains are "limited and highly conditional", and model selection on source validation recovers only 26–53% of oracle gain. With 6 drivers, prioritize per-driver or per-trip normalization, invariant features, augmentation and honest LODO model selection over adversarial or IRM machinery.

### Cited Findings
- Napoli & Borin (Sept 2026) ran more than 410k experiments covering 4 HAR backbones, 13 objectives, 5 initializations and 4 architectural configurations, under cross-dataset (CD) and cross-position (CP) shift.
  - In CD, "no alternative objective significantly outperforms ERM" and several degrade it. ERM++ is the best alternative (+0.8 pp, not significant; 52.9% of runs beat ERM).
  - Architectural changes (Dynamic DG) give the clearest standalone gains.
  - Source-validation selection recovers only 53% (CD) and 26% (CP) of the oracle gain. — [arXiv 2609.14863](https://arxiv.org/abs/2609.14863v1) [verified, full text extracted]
- A HAR study comparing handcrafted and deep features out of distribution reports that handcrafted features may generalize better across domains. — [PMC9572241](https://pmc.ncbi.nlm.nih.gov/articles/PMC9572241) [verified via snippet]
- Cross-domain HAR: deep models degrade significantly on unseen datasets even after controlling for confounds. — [Cambridge HASCA 2022](https://mobile-systems.cl.cam.ac.uk/papers/hasca22.pdf) [verified via snippet]
- A subject-adversarial (DANN-style) HAR framework evaluated with LOSO on PAMAP2, MHEALTH and REALDISP. — [arXiv 2603.05371](https://arxiv.org/abs/2603.05371) [verified via snippet]. In an EEG LOSO table, a DANN baseline reached 54.6±8.0% vs 82.5% for a tailored method. — [arXiv 2510.17475](https://arxiv.org/pdf/2510.17475) [verified via snippet]
- Canonical [not re-fetched]:
  - DomainBed: tuned ERM is competitive with DG methods (Gulrajani & Lopez-Paz, ICLR 2021) — [arXiv 2007.01434](https://arxiv.org/abs/2007.01434)
  - DANN (Ganin et al., JMLR 2016) — [arXiv 1505.07818](https://arxiv.org/abs/1505.07818)
  - GroupDRO (Sagawa et al., ICLR 2020) — [arXiv 1911.08731](https://arxiv.org/abs/1911.08731)
  - IRM (Arjovsky et al. 2019) — [arXiv 1907.02893](https://arxiv.org/abs/1907.02893)
  - Reversible instance normalization, RevIN (Kim et al., ICLR 2022), for distribution shift in time series — [OpenReview](https://openreview.net/forum?id=cGDAkQo1C0p)
  - Trees outperform deep nets on medium-size tabular data (Grinsztajn et al., NeurIPS 2022) — [arXiv 2207.08815](https://arxiv.org/abs/2207.08815)

### Inferences
- Highest-value cross-driver techniques at this scale:
  1. **Per-trip (or per-driver) normalization**: z-score or robust-scale (median/IQR) each signal within the trip, or compute features relative to the trip's own baseline (percentile ranks, ratios to the trip median). This removes vehicle and smartphone-mount and driver-baseline offsets. It is test-time-legal because it uses only unlabeled test-trip data, a form of test-time adaptation. Also keep a few absolute features, because aggressive driving is partly *absolute* (harsh braking g-levels).
  2. **Scale- and unit-invariant features**: ratios, signs, zero-crossing rates, entropy, rank-based statistics, quantiles of jerk normalized by the trip's std.
  3. **Augmentation for invariance**: random amplitude scaling (0.7–1.3), additive noise, axis dropout and speed masking during training. This doubles as robustness training for Q4.
  4. **Group-balanced reweighting** (driver × class), a cheap stand-in for GroupDRO. For GBDT, set sample_weight so that each driver contributes equally and the classes are balanced. GroupDRO proper requires a neural net.
  5. DANN or IRM: with only 5 training domains per fold, expect low and unstable gains (consistent with 2609.14863). Optional, as an ablation only.
- LODO practice:
  - Report per-driver macro-F1 (6 folds), the mean ± std, and the worst driver.
  - Run nested LODO for hyperparameters: leave-one-driver-out inside the training drivers, or GroupKFold by driver, never by row.
  - Never tune thresholds on the test driver.
  - Pool predictions across folds and also report the pooled confusion matrix.
  - With 6 drivers the std across folds will be large (±0.1 macro-F1 is plausible). Differences under ~0.03 are not meaningful, so use a paired comparison across folds or a bootstrap over trips.

### Gaps
- No driving-specific (vehicle dynamics) DG benchmark comparing normalization, DANN and GroupDRO was found.

## Q4. Robustness to distribution shift (scaling, noise, missing speed, dropped axis, imbalance)

### Takeaway
The cheapest effective defences are corruption-matched training augmentation, invariant or normalized features, models that natively handle missing values (LightGBM/XGBoost NaN handling), and per-configuration fallback models (an "A/B/C" ensemble routed by which signals are present).

### Cited Findings
- HAR DG evidence: the benefits of single components are conditional, while combinations can be super-additive. — [arXiv 2609.14863](https://arxiv.org/abs/2609.14863v1) [verified]
- GBDT natively handles missing values by learning default split directions (LightGBM docs) [canonical, not re-fetched] — [LightGBM docs](https://lightgbm.readthedocs.io/en/latest/Advanced-Topics.html)

### Inferences
- Robustness protocol:
  - Corruption types: amplitude ×{0.5, 0.8, 1.2, 2.0}, Gaussian noise at SNR levels, speed set to NaN, one acceleration axis zeroed or NaN, and test-set class rebalancing or resampling.
  - For each, report macro-F1 and drowsy recall vs severity (a "corruption curve", analogous to ImageNet-C).
  - Train with random signal dropout (zero or NaN a modality with p=0.1–0.3) so the model does not route everything through one channel.
- Per-trip normalization makes the model trivially invariant to global amplitude scaling. That is a strong, explainable result to show.
- For a dropped axis, use orientation-invariant features (horizontal acceleration magnitude sqrt(ax²+ay²) and its jerk) in addition to per-axis features.
- Class imbalance: use class weights or the balanced-softmax / logit adjustment of Menon et al. 2021 [canonical] — [arXiv 2007.07314](https://arxiv.org/abs/2007.07314). Also post-hoc threshold or prior adjustment tuned on inner LODO, which matters a lot for drowsy recall.

### Gaps
- No driving-specific corruption-robustness benchmark was found.

## Q5. Time-series features at 1 Hz and model choice (MiniRocket, catch22, tsfresh, TCN vs GBDT)

### Takeaway
On CPU with about 31k rows, the strongest practical pipeline is rolling-window handcrafted and statistical features (multi-scale windows 10/30/60/120 s) fed to a GBDT. MiniRocket on multichannel windows is a fast, strong complementary feature set: it runs the 109-dataset UCR benchmark in about 8 minutes on one core. catch22 alone is weak but cheap and adds interpretable features. A small TCN is unlikely to beat GBDT on this data size but can be used in an ensemble.

### Cited Findings
- MiniRocket is up to 75× faster than ROCKET with essentially the same accuracy. On one CPU core the full UCR 109 datasets take about 8 min (vs about 2 h for ROCKET). The authors recommend it as the default ROCKET variant. — [Dempster, Schmidt & Webb, KDD 2021, arXiv 2012.08791](https://arxiv.org/abs/2012.08791) [verified]
- ROCKET: 10,000 random convolutional kernels plus a linear classifier, state-of-the-art accuracy at low compute. — [arXiv 1910.13051](https://arxiv.org/pdf/1910.13051) [verified via snippet]
- catch22 "on its own … is fast, but highly inaccurate", while catch22-based interval forests (CIF) are significantly more accurate. — [arXiv 2012.08791](https://arxiv.org/abs/2012.08791) [verified via snippet]
- Handcrafted features may generalize better across domains than deep features. — [PMC9572241](https://pmc.ncbi.nlm.nih.gov/articles/PMC9572241) [verified via snippet]
- Canonical [not re-fetched]:
  - catch22 (Lubba et al., DMKD 2019) — [arXiv 1901.10200](https://arxiv.org/abs/1901.10200)
  - tsfresh with FRESH hypothesis-test feature selection (Christ et al., Neurocomputing 2018) — [docs](https://tsfresh.readthedocs.io)
  - sktime / aeon provide MiniRocketMultivariate and Catch22 transformers — [sktime docs](https://www.sktime.net)
  - Trees beat deep learning on medium tabular data — [arXiv 2207.08815](https://arxiv.org/abs/2207.08815)

### Inferences
- Feature families at 1 Hz:
  - Per signal over rolling windows: mean, std, IQR, quantiles, min/max.
  - Jerk: first difference of acceleration; at 1 Hz this is a coarse jerk, so treat it as acceleration change per second.
  - Counts of threshold exceedances (harsh accel, brake and turn events, using trip-normalized thresholds).
  - Zero-crossing and sign-reversal rates of lateral acceleration and yaw-rate proxy (heading change from GPS course).
  - Sample or permutation entropy and spectral energy bands (only up to 0.5 Hz Nyquist).
  - Speed CV, speed-limit-relative speed if available, and autocorrelation at lags 1–10.
  - Time since the last "event".
- Window length matters more than the model. Drowsiness manifests over minutes (slow drifts, rising variability over time), so add long windows (120–300 s) and *trend* features (slope of rolling std over the trip, time-on-trip). Watch for leakage: time-on-trip may be a spurious correlate.
- Use causal (past-only) windows if the competition evaluates online. Centred windows are fine for offline scoring but should be declared.
- Post-hoc temporal smoothing of predicted probabilities (EMA or HMM/Viterbi with a sticky transition matrix) typically gives large gains for segment-wise behaviour labels. Behaviour is persistent within trip segments, so this is likely one of the highest-ROI tricks.
- MiniRocket: apply it to 60–120 s windows of (speed, ax, ay, az, yaw) at 1 Hz. Note that MiniRocket requires a series length ≥ 9. Use ~1–2k features with a ridge or logistic classifier, or concatenate them to the GBDT after PCA. Per-window z-normalization inside MiniRocket gives scale invariance.

### Gaps
- No 1 Hz driving-specific comparison of MiniRocket vs GBDT-on-features was found.

## Q6. Drowsiness from vehicle dynamics only: what signals, and how strong is the evidence?

### Takeaway
The strongest non-camera drowsiness signals in the literature are *steering-wheel* based: steering entropy, approximate entropy, reversal rates, micro-corrections and SD of steering angle. They are sampled at ≥10 Hz and validated mainly in simulators, with lane-position variability as a co-predictor. Without steering angle and lane data and at 1 Hz, only weak proxies remain: lateral-acceleration and yaw variability, low-frequency weaving, speed variability and drift, and reduced manoeuvre activity. Evidence for their strength at 1 Hz is thin, so expect drowsy recall to be the bottleneck.

### Cited Findings
- Approximate entropy of steering wheel angle over sliding windows was used for real-driving fatigue detection (Li et al., Sensors 2017). — [PMC5375781](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5375781/) [verified via snippet]
- Steering angle plus velocity data were used for drowsiness detection with feature selection (Sensors 2019). — [PMC6412352](https://pmc.ncbi.nlm.nih.gov/articles/PMC6412352) [verified via snippet]
- Simulator study: the two best fatigue predictors were steering wheel movement variability and lane position variability. Steering variability predicts lane-position variability early. — [ScienceDaily 2014](https://sciencedaily.com/releases/2014/04/140423170911.htm) [verified via snippet; secondary press source]
- Speed strongly modulates steering behaviour: at low speed even alert drivers show more macro and fewer micro corrections, while above about 65 km/h alert drivers show more micro-corrections. Speed should therefore be a conditioning variable. — [Chalmers thesis](https://odr.chalmers.se/bitstreams/f8a0850c-e10d-40da-9ce2-0dec9cfa17f0/download) [verified via snippet]
- Steering-entropy patents note entropy needs only a steering angle sensor, with no lane data, and that entropy falls with drowsiness while rising with workload. — [US 7719431](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/7719431) [verified via snippet; patent, not peer-reviewed]
- Steering and lane drowsiness features vary greatly with route, road type, curvature and traffic (Friedrichs & Yang, EUSIPCO 2010). — [Stuttgart PDF](https://www.iss.uni-stuttgart.de/forschung/publikationen/friedrichs-eusipco2010.pdf) [verified via snippet]
- A naturalistic drowsiness study (DOT/VTTI) used lane deviation, yaw rate, lane departures and lane changes per epoch with tree-based classifiers. — [ROSAP dot 53435](https://rosap.ntl.bts.gov/view/dot/53435/dot_53435_DS1.pdf); [VT paper](https://people.cs.vt.edu/~naren/papers/identifying-distracted-drowsy.pdf) [verified via snippet]

### Inferences
- Physics caveat: steering micro-corrections occur at about 0.1–2 Hz and above. At 1 Hz (Nyquist 0.5 Hz) most of that band is aliased or lost. The usable residuals are low-frequency lateral weaving (0.02–0.2 Hz), occasional large corrective jerks and slower speed control. Hence the 1 Hz ceiling on drowsy detection is genuinely low.
- In UAH-DriveSet, drowsy behaviour was *simulated* by drivers, which typically means lane wandering and sudden corrections. That makes the label partially defined by lane-related events. If the provided 1 Hz table contains lane-derived columns (lateral position, lane-change or drift counts), they will dominate drowsy predictions. That is both the biggest headroom and the biggest shortcut risk (Q8).
- Candidate drowsy proxies at 1 Hz:
  - Rolling std, entropy and spectral power of lateral acceleration and of heading-rate (GPS course difference) in the 0.02–0.2 Hz band
  - Number of lateral sign reversals per minute
  - Speed coefficient of variation and low-frequency speed oscillation
  - Fewer and smaller longitudinal events (lower activity than normal)
  - Speed below the road's typical speed (if road type or speed limit is known)
  - Pattern of long low-variance periods punctuated by abrupt lateral corrections, captured as kurtosis of lateral jerk

### Gaps
- No study quantifying drowsiness detection accuracy from 1 Hz smartphone IMU/GPS without steering or lane signals was found. Evidence strength at this rate is unknown.

## Q7. Feature selection and efficiency (A: speed, B: speed + accel, C: all)

### Takeaway
Use LODO-evaluated grouped selection: SHAP or permutation importance computed out-of-fold, then forward selection over signal *groups*, and report a Pareto front of macro-F1 vs number of sensors or features. mRMR is a fast filter for de-redundancy. tsfresh's FRESH filter is useful but supervised on noisy labels, so do it inside folds.

### Cited Findings
- Canonical [not re-fetched]:
  - SHAP / TreeSHAP (Lundberg & Lee, NeurIPS 2017; Lundberg et al., Nat. Mach. Intell. 2020) — [arXiv 1705.07874](https://arxiv.org/abs/1705.07874); [docs](https://shap.readthedocs.io)
  - mRMR (Peng, Long & Ding, TPAMI 2005) — [DOI 10.1109/TPAMI.2005.159](https://doi.org/10.1109/TPAMI.2005.159)
  - Sequential feature selection in scikit-learn — [SequentialFeatureSelector](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SequentialFeatureSelector.html)
  - tsfresh FRESH — [docs](https://tsfresh.readthedocs.io)

### Inferences
- Protocol:
  1. Define signal groups (speed, ax, ay, az, gyro/yaw, GPS course and altitude, any lane or semantic columns).
  2. Run greedy forward selection over groups with LODO macro-F1 as the criterion. Use a fixed model and hyperparameters to avoid confounding.
  3. Plot a Pareto chart of macro-F1 and drowsy recall vs the number of signals, plus feature-extraction time.
  4. Mark A, B and C on the chart.
- Expectation from domain logic: A (speed only) should separate aggressive reasonably via speed variability and acceleration-from-speed-derivative, and drowsy poorly. B adds lateral dynamics, which give the main aggressive gains and some drowsy gains. C adds gyro and GPS course, with modest gains unless lane or semantic columns exist. Note that the derivative of speed gives a longitudinal acceleration proxy even in A.
- Use SHAP *grouped* by signal (sum of |SHAP| over features derived from each signal) to make the importance comparable to the A/B/C ablation. Compare ablation drop vs SHAP rank. Discrepancies reveal redundancy.

### Gaps
- No driving-specific Pareto sensor-selection study was retrieved.

## Q8. Uncertainty: selective classification, conformal prediction, calibration

### Takeaway
Implement an "uncertain" state via (a) thresholding max-probability or margin on calibrated probabilities and plotting risk-coverage curves, and (b) class-conditional (Mondrian) conformal prediction sets, where a set with more than one label means uncertain. Class-conditional calibration is important because marginal conformal under-covers minority classes such as drowsy. Calibrate on held-out *drivers* (inner LODO), not random rows.

### Cited Findings
- APS (Romano, Sesia & Candès, NeurIPS 2020): adaptive conformity score with better approximate conditional coverage, but sets can be large. — [NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/244edd7e85dc81602b7615cd705545f5-Abstract.html) [verified]
- RAPS (Angelopoulos et al., ICLR 2021) regularizes APS for smaller, stable sets: ImageNet average set size 19 → 2 at α = 10%. — [arXiv 2009.14193](https://ar5iv.labs.arxiv.org/html/2009.14193); [code](https://github.com/aangelopoulos/conformal_classification/) [verified]
- Class-conditional (Mondrian) conformal guarantees P(Y ∈ C(X) | Y = y) ≥ 1−α per class, at the cost of needing enough calibration points per class. Clustered conformal helps with many classes. — [Ding et al., NeurIPS 2023, arXiv 2306.09335](https://arxiv.org/pdf/2306.09335) [verified]
- Marginal conformal under-covers the minority class, and a class-conditional fix recovers it (2026). — [arXiv 2607.06605](https://arxiv.org/pdf/2607.06605) [verified via snippet]
- Cost-sensitive conformal with human-in-the-loop abstention for imbalanced decisions. — [arXiv 2607.27143](https://arxiv.org/pdf/2607.27143) [verified via snippet]
- Canonical [not re-fetched]:
  - Selective classification and risk-coverage (Geifman & El-Yaniv, NeurIPS 2017) — [arXiv 1705.08500](https://arxiv.org/abs/1705.08500)
  - Temperature scaling (Guo et al., ICML 2017) — [arXiv 1706.04599](https://arxiv.org/abs/1706.04599)
  - MAPIE library — [docs](https://mapie.readthedocs.io)

### Inferences
- Exchangeability is violated across drivers. Conformal coverage on an unseen driver is only approximate, so report empirical per-driver coverage and calibrate with inner-LODO out-of-fold scores.
- Report the following:
  - The risk-coverage curve, with AURC
  - Macro-F1 and drowsy recall at coverage of 100/90/80/70%
  - The fraction of true-drowsy samples routed to "uncertain"
  - Selective error vs the "clear/ambiguous" split from label confidence (ratio margin). This links Q1/Q2 and Q8: does the model abstain on samples where the DriveSafe ratios were themselves ambiguous?
- An ensemble disagreement score (variance across bagged GBDTs or across A/B/C models) is a cheap epistemic signal to combine with softmax margin.

### Gaps
- No driving-specific conformal or selective classification study was retrieved.

## Q9. XAI and shortcut detection

### Takeaway
For a GBDT feature pipeline, TreeSHAP plus grouped permutation importance (computed on LODO test folds) plus signal-group ablations is the efficient XAI stack. Integrated gradients is needed only if a neural sequence model is used. Shortcut tests should specifically probe driver ID, vehicle, road type or route, trip position or time-on-trip, and any lane or semantic columns.

### Cited Findings
- Canonical [not re-fetched]:
  - Shortcut learning (Geirhos et al., Nat. Mach. Intell. 2020) — [arXiv 2004.07780](https://arxiv.org/abs/2004.07780)
  - SHAP — [arXiv 1705.07874](https://arxiv.org/abs/1705.07874)
  - Integrated gradients (Sundararajan et al., ICML 2017) — [arXiv 1703.01365](https://arxiv.org/abs/1703.01365)
  - Permutation importance in scikit-learn — [docs](https://scikit-learn.org/stable/modules/permutation_importance.html)
- Random within-driver splits inflate results via driver leakage. — [arXiv 2606.29548](https://arxiv.org/pdf/2606.29548) [verified via snippet]
- Route, road type, curvature and traffic strongly affect drowsiness features. — [Friedrichs & Yang 2010](https://www.iss.uni-stuttgart.de/forschung/publikationen/friedrichs-eusipco2010.pdf) [verified via snippet]

### Inferences
- Concrete shortcut probes, all CPU-cheap:
  1. **Driver-ID probe**: train a classifier to predict driver from the features. High accuracy means the features encode identity, and the in-distribution vs LODO gap measures the reliance on it.
  2. **Road-type confound**: UAH has motorway vs secondary routes, with fixed routes per behaviour. Evaluate macro-F1 *within* road type and check whether road type (inferable from speed) predicts class. Speed-only config A may score partly by detecting road segments.
  3. **Route-position shortcut**: all drivers drive the same two routes. Features like GPS lat/lon, altitude, or time-on-trip can map to route segments where scripted behaviours occurred. Remove absolute GPS position and altitude, then test the drop.
  4. **Counterfactual tests**: perturb only lateral features (scale or shuffle within window) and measure the change in drowsy probability. Do the same with speed. Use time-shuffling within windows to test whether temporal order matters (that is, whether the model uses temporal patterns or just distributions).
  5. **Label-source probe**: if DriveSafe ratios are computed from specific events (harsh accelerations, lane drifts), check whether the model merely reimplements those event detectors. That is acceptable but should be stated.
- Temporal-pattern explanation: SHAP on multi-window features (10 vs 60 vs 300 s) shows which time scales matter. For a TCN, integrated gradients over time gives saliency maps per class, averaged over drowsy segments.

### Gaps
- No published shortcut analysis of UAH-DriveSet was found.

## Q10. Creative ideas and realistic headroom assessment

### Takeaway
With 6 drivers, 40 trips, 1 Hz data and heuristic labels, the realistic LODO macro-F1 ceiling for strict per-row classification is likely about 0.60–0.70 (an inference, not a cited figure). The largest gains are expected from temporal context and smoothing, per-trip normalization, soft-label training and class-prior or threshold tuning for drowsy, not from sophisticated noisy-label or DG algorithms. Fold-to-fold variance across 6 drivers will be on the order of the improvements, so statistical care matters.

### Cited Findings
- DG objectives add about 0 to +2 pp over ERM on HAR at best. — [arXiv 2609.14863](https://arxiv.org/abs/2609.14863v1) [verified]
- Noise-handling for GBDT gives inconsistent accuracy gains beyond early stopping. — [arXiv 2409.08647](https://arxiv.org/html/2409.08647v2) [verified]
- Trip-level motif aggregation identified held-out-driver behaviour for 6 of 7 trips, failing on the drowsy secondary trip. — [arXiv 2007.03727](https://arxiv.org/pdf/2007.03727) [verified]

### Inferences
Expected gain per idea, in macro-F1 points on the 0.52 baseline (rough priors, not measured):
- **Temporal smoothing / HMM decoding of per-second probabilities: +5–15 pts** (likely the largest single gain, because labels are persistent).
- **Multi-scale long windows (60–300 s) and trend features: +3–8.**
- **Per-trip normalization plus scale-invariant features: +2–6 cross-driver**, plus near-total invariance to the amplitude-scaling corruption.
- **Drowsy threshold or logit adjustment: +2–5 macro-F1 and large drowsy-recall gains**, with a precision trade-off.
- **Soft-label (ratio) training via weighted row duplication: 0 to +3 F1**, plus better calibration and noise robustness.
- **cleanlab or loss-based reweighting: 0 to +2 clean; larger benefit only under injected noise.**
- **DANN, IRM or GroupDRO: about 0 ± 2; not a priority.**
- **MiniRocket features on top of handcrafted features: 0 to +3.**

Creative ideas:
1. **Trip-context features**: compute each window's features relative to the same trip's distribution (percentile rank within trip), giving test-time adaptation with no labels.
2. **Two-stage hierarchical model**: aggressive vs non-aggressive (easy), then drowsy vs normal with a specialized long-window lateral-variability model and a tuned threshold.
3. **Teacher-student self-distillation**: a GBDT teacher on soft labels produces out-of-fold probabilities, which are blended with the DriveSafe ratios as new soft targets ("label refinement", like bootstrapping), then the student is retrained.
4. **Pseudo-labelling of the unseen test driver**, if allowed: unlabeled test rows are visible, so do one round of confident pseudo-labels from the test driver, retrain and predict (transductive domain adaptation).
5. **Leave-one-route-type-out as a second shift axis**: report motorway→secondary generalization, which strengthens the cross-domain story.
6. **Signal-availability-routed ensemble**: A, B and C models are trained, and at inference the model matching the available signals is used. This makes missing-speed or dropped-axis robustness essentially free and doubles as the feature-efficiency analysis.
7. **Label-confidence curriculum**: train first on "clear" samples (ratio margin > τ), then add ambiguous ones with lower weights. Report the clear-subset vs ambiguous-subset error separately.

### Gaps
- No empirical study gives an upper bound for 1 Hz, LODO, 3-class UAH-DriveSet performance. The headroom figures above are reasoned estimates only.
- Whether the competition data includes lane or semantic columns derived by DriveSafe is critical. It determines whether drowsy can be detected at all and whether the result is a shortcut. This should be checked in the data.
