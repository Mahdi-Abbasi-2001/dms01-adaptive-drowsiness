# DMS-01: Safe, Unsupervised, Online Personalization of an EAR-only Drowsiness Detector — Methods Catalogue

Scope: CPU-only, Python, 72 h. The input is one EAR value per frame plus labels, from NTHU-DDD (4 drivers, 27 sequences). Requirements cover the base model, self-calibration, safe label-free continual learning, uncertainty, and the scenarios (new driver, starting drowsy, gradual drift, long drowsiness, sudden switch, returning driver, noise, missing data, limited training data, adaptation off).

Note on sourcing: citations marked "(from prior knowledge; URL not re-fetched this session)" are well-known papers whose arXiv IDs I am confident of, but I did not open them in this session. Everything else was confirmed through search results or a fetched page.

---

## Q1. Which test-time adaptation (TTA) methods are safe under label shift and biased streams (e.g., an all-drowsy stream)?

### Takeaway
None of the entropy-minimization TTA methods (TENT, EATA, SAR, CoTTA) are safe by default on a temporally correlated, single-class stream. They were designed for label-i.i.d. batches, and long-horizon studies show most of them eventually collapse below the non-adapted model. The pieces worth borrowing are the safety components: class- or prediction-balanced memory (NOTE PBRS, RoTTA), robust slow statistics (RoTTA), anchoring or stochastic restoration to the source (CoTTA), reliability filtering (EATA/SAR), and collapse-triggered reset (RDumb, PeTTA, ASR). For a 1-D EAR model, the most defensible "TTA" is adapting only the input normalization (per-driver location and scale of open-eye EAR), not the classifier weights.

### Cited Findings
- TENT (Wang et al., ICLR 2021) minimizes prediction entropy and updates only the BN affine parameters (from prior knowledge; URL not re-fetched): https://arxiv.org/abs/2006.10726
- Test-time BN statistic re-estimation ("covariate shift adaptation", Schneider et al., NeurIPS 2020) replaces source BN statistics with target statistics (from prior knowledge; URL not re-fetched): https://arxiv.org/abs/2006.16971
- RDumb (Press et al.): over long horizons "eventually all but one state-of-the-art methods collapse and perform worse than a non-adapting model". TENT gradually becomes less accurate than the pretrained model. A periodic reset to pretrained weights performs better than or on par with the state of the art — [RDumb, arXiv 2306.05401](https://arxiv.org/abs/2306.05401v2)
- PeTTA (Hoang et al., 2024, "Persistent Test-time Adaptation in Recurring Testing Scenarios") detects collapse by measuring divergence from source statistics and is reported (by its authors) to be better than RDumb across datasets and reset frequencies. This is relevant to the "returning driver" scenario — [PeTTA, arXiv 2311.18193](https://arxiv.org/pdf/2311.18193)
- ASR (Lim, Hwang, Lee; listed as ICLR 2026 in one source, arXiv 2603.03796) describes collapse as error accumulating until the model "predicts only a few classes". It resets adaptively and selectively by comparing the current prediction concentration against a cumulative running value, and it evaluates under non-i.i.d. label streams (Dirichlet α=0.1). Code: https://github.com/YonseiML/asr — [ASR, arXiv 2603.03796](https://arxiv.org/html/2603.03796v1)
- NOTE (Gong et al., NeurIPS 2022) targets temporally correlated streams. It uses Instance-Aware BN plus Prediction-Balanced Reservoir Sampling (PBRS), which "simulates i.i.d. data stream from non-i.i.d. stream in a class-balanced manner". It works on single instances and updates about 0.02% of parameters — [NOTE, arXiv 2208.05117](https://arxiv.org/abs/2208.05117v3); [NeurIPS page](https://proceedings.neurips.cc/paper_files/paper/2022/hash/ae6c7dbd9429b3a75c41b5fb47e57c9e-Abstract.html)
- RoTTA (Yuan, Xie, Li; CVPR 2023) defines "practical TTA" with correlated samples and continual shift. It argues that correlated samples corrupt BN statistics and cause collapse. Its fix has three parts: robust statistics estimation (slow EMA of global statistics), category-balanced sampling that weighs timeliness and uncertainty (a memory bank), and time-aware reweighted teacher-student training — [RoTTA, arXiv 2303.13899](https://ar5iv.labs.arxiv.org/html/2303.13899)
- A 2024 survey-style follow-up notes that the instance statistics used by NOTE "can be quite unstable", while RoTTA stabilizes statistics through continual global EMA — [arXiv 2401.14619](https://arxiv.org/html/2401.14619v1)
- CoTTA (Wang et al., CVPR 2022) uses a weight-averaged (EMA) teacher with augmentation-averaged pseudo-labels, and "stochastically restores" a small fraction of weights to the source each iteration to limit forgetting — [CoTTA, arXiv 2203.13591](https://arxiv.org/pdf/2203.13591)
- SAR (Niu et al., ICLR 2023 oral) addresses collapse "in the wild" (mixed shifts, small batches, imbalanced label shift). It filters out high-entropy (unreliable) samples and adds a sharpness-aware update. The extended SAR2 adds feature regularization and warns that regularizing on unfiltered wild samples can hurt — [SAR, arXiv 2302.12400](https://arxiv.org/pdf/2302.12400); [SAR2, arXiv 2509.04977](https://arxiv.org/html/2509.04977v1); [code](https://github.com/mr-eggplant/sar)
- EATA (Niu et al., ICML 2022) selects reliable, non-redundant samples and adds a Fisher-weighted anti-forgetting regularizer. The SAR repo notes that EATA needs clean source data to compute the weight importances — [SAR repo](https://github.com/mr-eggplant/sar); EATA paper (from prior knowledge; URL not re-fetched): https://arxiv.org/abs/2204.02610
- Online label-shift adaptation without labels: Wu et al. 2021 reduce it to online learning (FTL/OGD) with regret bounds, and OGD was the most robust. EM prior re-estimation (Saerens et al. 2002) and bias-corrected-calibration EM (Alexandari et al. 2020) are strong baselines — [Wu et al., arXiv 2107.04520](https://arxiv.org/abs/2107.04520); [Bai et al. 2022, arXiv 2207.02121](https://arxiv.org/pdf/2207.02121); [Baby et al., arXiv 2305.19570](https://web3.arxiv.org/pdf/2305.19570); [online Dirichlet-prior EM, arXiv 2511.18615](https://arxiv.org/html/2511.18615v1)
- Domain closest to this task: "Calibration-Free EEG-based Driver Drowsiness Detection with Online TTA" (arXiv 2511.22030) updates only the BN affine parameters while keeping the pretrained BN statistics. It adds a memory bank selected by negative energy score and "persistence time", plus prototype learning, and reports an average F1 of 81.73%, 11.73 points above the best TTA baseline (the baselines are not named in the abstract) — [arXiv 2511.22030](https://arxiv.org/abs/2511.22030v1)

### Inferences
- Under an "all drowsy" stream, entropy minimization will sharpen whatever the model currently predicts. If the stream starts drowsy and the model is unsure, it can self-reinforce toward "alert" (the majority source class). This is exactly the unsafe-adaptation failure the metric penalizes. Any weight-updating TTA therefore needs (a) class-balanced memory (PBRS-style), (b) a hard asymmetry that never pushes probability mass from "drowsy" toward "alert" using pseudo-labels, and (c) collapse or reset triggers.
- Online label-shift estimation is a useful **signal**: the estimated drowsy prior rising is information to surface to the user, not something to "correct away". Do not apply prior correction that lowers the drowsy posterior when the drowsy prior is estimated high. Correct only upward, or not at all.
- With 1-D input and a small model (logistic regression or GBDT on window features, or a tiny 1-D CNN/GRU), "BN adaptation" reduces to per-driver feature standardization. That is the safest, highest-yield form of TTA here (see Q2/Q7).

### Gaps
- I could not read the ASR full text (only the PDF binary came through), so its exact collapse metric is unverified.
- I found no TTA paper that evaluates on a stream made entirely of one class for a long period. The safety of each method in that case is inferred, not reported.

---

## Q2. Personalization and subject adaptation for drowsiness, physiological, and wearable time series (EAR baselines, blink calibration, Bayesian/Kalman driver models)

### Takeaway
The literature agrees that between-subject differences in eye-closure metrics are large and stable, so per-driver baselines are needed. Existing EAR systems personalize with an explicit calibration step (5 s neutral pose) and report only modest gains of about 2–3%. A fully unsupervised, continuously updated EAR baseline that does not assume an alert start appears to be **unpublished**, which is a chance to stand out. Patent literature points to the right statistic: derive the baseline from the per-driver distribution (the max/upper-quantile open-eye EAR, and the "normal" blink-duration mode), not from the first N seconds.

### Cited Findings
- EAR (Soukupová & Čech, CVWW 2016) is the ratio of vertical eyelid distances to horizontal eye width, computed from landmarks. The authors chose a temporal-window SVM over a fixed threshold (their figure shows 0.2) because a single low EAR can come from a squint or a yawn. They also describe an HMM variant — [Soukupová & Čech 2016](https://vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf); [tech report](https://cmp.felk.cvut.cz/ftp/articles/cech/Soukupova-TR-2016-05.pdf)
- Personalized EAR/MAR thresholds with a short calibration while the driver is seated with a neutral face improve accuracy by only about 2–3% over fixed thresholds — [arXiv 2604.22479](https://arxiv.org/pdf/2604.22479)
- An Android system requires a 5-s initial calibration to estimate the user's baseline EAR — [SBC ENIAC paper](https://sol.sbc.org.br/index.php/eniac/article/download/46908/46665/)
- Patents describe auto-calibration: the maximum EAR over a frame sequence sets the "normal maximum aspect ratio for an open eye state … for this particular subject", and the minimum EAR is set per user. One patent warns that reusing stored calibration can apply stale data when conditions change — [US 11341756](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11341756); [US 10740633](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10740633)
- Patent US5786765A: fixed blink-duration thresholds fail because individuals differ substantially in their blink-duration distributions. It builds each driver's distribution from the start of driving and sets the threshold from their normal (low-drowsiness) blink duration — [US5786765A](https://patents.google.com/patent/US5786765A/en)
- Ocular-index research notes "significant individual differences … across subjects", with consistent within-subject relationships to sleepiness. Between-subject differences are stable across sleep-deprivation exposures. Blink duration shows only circadian (not homeostatic) effects, unlike the other ocular measures — [Frontiers in Neuroscience 2017](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2017.00012/pdf); [PMC4418540](https://pmc.ncbi.nlm.nih.gov/articles/PMC4418540)
- The k-NN blink and head-movement drowsiness paper notes that differences between individuals' blinking behaviour "can be tremendous" — [arXiv 2009.13276](https://arxiv.org/pdf/2009.13276)
- EAR has higher variance under viewpoint changes than an eyelid-angle metric (ELA), and datasets including NTHU-DDD differ in setup, frame rate, and annotation quality — [Blinking Beyond EAR, arXiv 2511.19519](https://arxiv.org/html/2511.19519v1)
- Domain-specific normalization per driver (each driver treated as its own domain) for cross-driver generalization — [arXiv 2312.09461](https://arxiv.org/pdf/2312.09461). EEG cross-driver domain generalization reports 81.34% leave-one-out accuracy — [record](https://vufind-test.katalog.k.utb.cz/SummonRecord/FETCH-LOGICAL-c220t-50a99c01b48df559d017afdc0aa27673765a376dfbce6e98d9060cfc2aa2f1f33). OwARR uses online weighted adaptation regularization for EEG drowsiness regression — [arXiv 1702.02901](https://arxiv.org/pdf/1702.02901)
- UTA-RLDD (60 subjects, about 30 h, alert / low-vigilance / drowsy) has a baseline temporal model on sequential blink features that "produces higher accuracy than human judgment" — [arXiv 1904.07312](https://arxiv.org/pdf/1904.07312)

### Inferences (concrete techniques for DMS-01)
- **Robust open-eye baseline without assuming an alert start:** estimate the open-eye level as a high quantile (e.g., the 80–95th percentile) of EAR over a rolling window, using frames that are not inside detected blinks. Even a drowsy driver opens their eyes between closures, so the upper envelope remains identifiable. Track it with a **Kalman filter or local-level model** (random-walk state, observation = rolling upper quantile) whose process noise is small, so drift is followed slowly and sudden steps are handled by the change detector (Q3). Also track the closed-eye floor (a low quantile) and normalize as `ear_n = (ear − floor)/(open − floor)`. This is scale- and offset-invariant, which handles eye-size differences.
- **Asymmetric update rule (the key safety idea):** update the open-eye baseline only *upward* quickly and *downward* slowly, with a hard floor at a population prior (e.g., do not let the personal open level fall below the 5th percentile of training drivers' open levels unless a change detector confirms a new driver). Under prolonged drowsiness, the upper envelope sinks, and this rule stops the baseline from following it down. That prevents "learning drowsy as normal".
- **Hierarchical Bayesian prior:** fit a population prior (mean and variance of each driver's open level, blink-duration median, and blink rate) on the training drivers. For a new driver, compute the posterior with a conjugate Normal-Normal update. Early on, the population prior dominates (safe for a drowsy start), and the personal estimate dominates once evidence accumulates. With 4 training drivers the prior variance is poorly estimated. Inflate it, or use leave-one-driver-out empirical Bayes.
- Expected gain: the literature (2–3% for threshold personalization) suggests adaptation gains will be modest in absolute accuracy but can be meaningful on the **worst driver** (an outlier eye size), which is a scored metric.

### Gaps
- No published unsupervised, prompt-free, continuously updated EAR baseline evaluation was found.
- No reported leave-one-subject-out EAR-only accuracy on NTHU-DDD was found. The "99%" figures for EAR+MAR+head pose systems do not state subject-independent splits ([encyclopedia.pub entry](https://encyclopedia.pub/entry/history/compare_revision/102201/-1)).

---

## Q3. Drift and change detection for streams; detecting a change of user; driver profile banks for a returning driver

### Takeaway
River provides ready-made, CPU-cheap detectors (ADWIN, KSWIN, PageHinkley, and binary DDM). For DMS-01, run them on **label-free statistics of the open-eye level** (rolling upper quantile, blink-amplitude statistics), not on model error (which needs labels). Separate slow drift (track with the Kalman baseline) from abrupt steps (a driver switch, so trigger re-identification against a profile bank). Drowsiness itself changes blink duration and PERCLOS but should change the open-eye ceiling much less, which helps tell a driver switch apart from drowsiness onset.

### Cited Findings
- `river.drift.ADWIN(delta=0.002, clock=32, max_buckets=5, min_window_length=5, grace_period=10)`; feed with `update(x)` and check `drift_detected`. `river.drift` also contains KSWIN, PageHinkley, DummyDriftDetector, NoDrift, DriftRetrainingClassifier, and `binary.DDM` — [River ADWIN docs](https://riverml.xyz/latest/api/drift/ADWIN/)
- ADWIN keeps a variable-length window with statistical guarantees (Bifet & Gavaldà 2007). KSWIN is a Kolmogorov–Smirnov test over a sliding window. Page-Hinkley tracks a running mean and cumulative deviation — [datadriftR reference](https://ftp.fau.de/cran/web/packages/datadriftR/refman/datadriftR.html); [irithyll drift module](https://docs.rs/irithyll-core/1.0.0/src/irithyll_core/drift/mod.rs.html)
- River is a Python library for online ML with drift detection built in — [River GitHub](https://github.com/online-ml/river)
- Collapse-triggered reset (PeTTA, divergence from source statistics) and prediction-concentration-triggered reset (ASR) are the TTA-side analogues of drift detection — [PeTTA](https://arxiv.org/pdf/2311.18193); [ASR](https://arxiv.org/html/2603.03796v1)
- The "recurring testing scenario" in PeTTA is the TTA framing of a returning driver — [PeTTA](https://arxiv.org/pdf/2311.18193)

### Inferences (concrete design)
- **Two-speed change handling:** (1) a Kalman local-level model absorbs gradual drift (lighting, posture); (2) Page-Hinkley (two-sided) or ADWIN on the rolling open-level estimate flags abrupt steps; (3) KSWIN on the distribution of normalized EAR over about 30–60 s windows catches shape changes (e.g., a new blink morphology).
- **Driver switch versus drowsiness onset:** a switch changes the open-eye ceiling *and* the closed-eye floor *and* blink amplitude together, as an affine transform of the whole EAR distribution. Drowsiness mainly changes temporal statistics (longer closures, higher PERCLOS, slower reopening) while the ceiling stays roughly put. A test could use the quantile-quantile slope and intercept between the current window and the stored profile: an affine fit with a large residual change in the low tail suggests drowsiness, and a clean affine shift suggests a new driver. *(Inference; not found in literature.)*
- **Profile bank:** store a compact per-driver fingerprint, such as the quantile vector of EAR (e.g., 5th–95th percentiles) of *non-drowsy-flagged* windows, blink-amplitude median, and blink-duration median, plus the adapted normalization parameters. On a detected step, match the new window against the bank with a 1-D Wasserstein or KS distance. Above a match threshold, **warm-start** from the stored profile (the returning-driver scenario). Otherwise start from the population prior. Only commit profile updates from windows the model is confident are *alert*, so the bank never stores drowsy behaviour as normal.
- Use a `grace_period` after any switch during which alarms rely on the population-prior (non-adapted) model. The adapted model takes over only after the posterior has tightened.

### Gaps
- I found no published method for user re-identification or switch detection from EAR alone. The affine-quantile test above is a proposal.
- I did not verify KSWIN or PageHinkley parameter defaults in River directly.

---

## Q4. Avoiding confirmation bias in self-training; never normalizing dangerous states; safe-adaptation guardrails

### Takeaway
Combine four layers: (a) a **frozen source model as an anchor and veto** (the alarm is the OR of the frozen and adapted models, so adaptation can only add alarms, never remove those the frozen model raises at high confidence); (b) **confidence-gated, class-balanced, asymmetric pseudo-labelling** (update only from confidently *alert* windows to learn "normal", never relabel drowsy-looking windows as alert); (c) an **EMA teacher with stochastic restoration** toward the source; (d) **monitored rollback** when the adapted model diverges from the anchor or its prediction distribution collapses.

### Cited Findings
- Entropy-based reliability filtering (EATA, SAR) removes unreliable samples before updates — [SAR](https://arxiv.org/pdf/2302.12400); [SAR repo](https://github.com/mr-eggplant/sar)
- Class-balanced memory (NOTE PBRS; RoTTA category-balanced sampling with timeliness and uncertainty) counters correlated streams — [NOTE](https://arxiv.org/abs/2208.05117v3); [RoTTA](https://ar5iv.labs.arxiv.org/html/2303.13899)
- EMA teacher plus stochastic restoration to source weights (CoTTA) limits error accumulation and forgetting — [CoTTA](https://arxiv.org/pdf/2203.13591)
- Periodic or triggered resets prevent long-term collapse (RDumb, PeTTA, ASR) — [RDumb](https://arxiv.org/abs/2306.05401v2); [PeTTA](https://arxiv.org/pdf/2311.18193); [ASR](https://arxiv.org/html/2603.03796v1)
- EEG drowsiness TTA keeps the pretrained normalization statistics fixed and selects memory samples by energy score and "persistence time", which is an example of conservative adaptation in this exact domain — [arXiv 2511.22030](https://arxiv.org/abs/2511.22030v1)
- Averaging hides long closures: "averaged data may conceal variability in duration of eyelid closure episodes, and more prolonged episodes indicate more extreme drowsiness" — [Frontiers 2017](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2017.00012/pdf)

### Inferences (guardrails to implement and show judges)
1. **Monotone safety constraint:** final drowsy score = max(frozen model score, adapted model score) for alarm purposes, or adaptation is allowed to change only the *normalization* (Q2) within bounds. This directly drives the "unsafe adaptation" metric toward 0 by construction.
2. **Physiological hard rules that adaptation cannot touch:** e.g., a normalized-closure event lasting ≥ about 1–1.5 s, or a long-closure count above a population-derived limit, always alarms. These rules sit on *normalized* EAR (so they are not "fixed EAR thresholds"). They are a safety floor, not the classifier.
3. **Asymmetric pseudo-labels:** only windows with p(alert) > τ_high from *both* models feed the "normal" statistics. Drowsy-leaning windows are never used to update the baseline. This is "positive-unlabelled" style learning of the normal class.
4. **Budgeted adaptation:** cap the cumulative change of personal parameters relative to the population prior (e.g., a Mahalanobis distance under the hierarchical prior). Exceeding the cap triggers a check.
5. **Shadow evaluation and rollback:** keep snapshot k−1. Compare the adapted model with the frozen model on a held-out *labelled source replay buffer* (from training drivers). If adapted accuracy on the source buffer drops by more than ε, or the adapted model's drowsy-rate on the target falls far below the frozen model's, roll back. This is cheap on a CPU.
6. **Prediction-concentration monitor (ASR-like):** if the adapted model predicts "alert" for more than X% of a long window while the frozen model's drowsy score keeps rising, freeze adaptation.

### Gaps
- I found no safety-specific paper ("safe TTA for safety-critical monitoring") with formal guarantees. These guardrails come from engineering inference built on the cited methods.

---

## Q5. Catastrophic forgetting: EWC, replay, adapters, snapshots, and rollback

### Takeaway
For a tiny 1-D model, the cheapest and most robust approach is **parameter isolation**: freeze the population model and adapt only a per-driver normalization or affine head stored in the profile bank, plus snapshots for rollback. Forgetting of other drivers then becomes structurally impossible (each driver has their own small adapter), and the forgetting measure is about 0. EWC and replay are secondary options if a shared head is adapted.

### Cited Findings
- EWC: a quadratic penalty weighted by Fisher information on important parameters (Kirkpatrick et al., PNAS 2017; from prior knowledge, URL not re-fetched): https://arxiv.org/abs/1612.00796
- EATA uses a Fisher-based anti-forgetting regularizer computed from clean source data — [SAR repo note](https://github.com/mr-eggplant/sar)
- CoTTA's stochastic restoration resets a small fraction of weights to the source each step, for long-term retention — [CoTTA](https://arxiv.org/pdf/2203.13591)
- NOTE updates only normalization and affine parameters (about 0.02% of parameters) — [NOTE](https://arxiv.org/abs/2208.05117v3)
- PeTTA targets recurring scenarios (domains revisited), which matches the returning-driver case — [PeTTA](https://arxiv.org/pdf/2311.18193)

### Inferences
- Forgetting measure: evaluate the source drivers before and after adaptation (the frozen base should be unchanged) and evaluate driver A after visiting B and returning (profile bank warm-start). Report both.
- Snapshot cadence: save personal parameters every N minutes when the guardrails pass. Rollback restores the last snapshot that passed the shadow evaluation.

### Gaps
- No EAR-specific forgetting results exist. Claims here are design-level.

---

## Q6. Uncertainty for time-series classifiers; selective prediction that never hides alarms

### Takeaway
Use cheap ensembles (bootstrap or seed ensembles of GBDT/logistic models, or 5 small 1-D CNNs) for epistemic uncertainty. Wrap them with **online adaptive conformal inference** (ACI / DtACI) to produce prediction *sets* with long-run coverage under shift. Define the output states so that `{drowsy}` → ALARM, `{alert, drowsy}` → "UNCERTAIN + ALARM-ELIGIBLE" (escalate, never suppress), and `{alert}` → OK. Use class-conditional (Mondrian) conformal so the drowsy class has its own coverage target (e.g., 95% recall-oriented).

### Cited Findings
- ACI (Gibbs & Candès, NeurIPS 2021) treats shift as a single parameter re-estimated online (α_t update) and achieves target long-run coverage without assumptions on the data-generating process. It wraps any black-box predictor — [arXiv 2106.00170](https://arxiv.org/abs/2106.00170v3); [NeurIPS](https://proceedings.neurips.cc/paper/2021/hash/0d441de75945e5acbc865406fc9a2559-Abstract.html)
- DtACI (Gibbs & Candès 2022, "Conformal Inference for Online Prediction with Arbitrary Distribution Shifts") tunes the step size online, needs no knowledge of the shift rate, and has small regret over all local windows — [arXiv 2208.08401](https://arxiv.org/abs/2208.08401v2)
- Conformal PID control (Angelopoulos, Candès, Tibshirani 2023) is another online-coverage option (from prior knowledge; URL not re-fetched): https://arxiv.org/abs/2307.16895
- Deep ensembles (Lakshminarayanan et al., NeurIPS 2017; from prior knowledge): https://arxiv.org/abs/1612.01474. MC dropout (Gal & Ghahramani, ICML 2016; from prior knowledge): https://arxiv.org/abs/1506.02142
- Energy scores were used for reliability in drowsiness TTA — [arXiv 2511.22030](https://arxiv.org/abs/2511.22030v1)

### Inferences
- ACI normally needs the true label to update α_t. In an unlabelled stream, update ACI only during labelled evaluation or on source replay. On the target, use the *frozen-model-versus-adapted disagreement* as a label-free proxy, and widen the sets when disagreement is high.
- Asymmetric costs: put the conformal "drowsy" coverage at 1−α_d with α_d small (high recall). Missing data and noise should *inflate* the set (more "uncertain"), and "uncertain" maps to the alarm-eligible state with a softer alert. This satisfies "uncertain must not suppress alarms".
- Missing observations: report the fraction of valid frames in the window as an input feature and as an uncertainty driver. Never impute "open eyes" (imputing closed or neutral is safer). Long gaps should raise an uncertainty or "sensor" state.

### Gaps
- I found no paper applying online conformal prediction to drowsiness detection specifically.

---

## Q7. Domain-knowledge features from EAR (PERCLOS, blink duration, frequency, closure speed, long closures, quantile self-normalization)

### Takeaway
Engineer windowed features on **self-normalized EAR**: PERCLOS (fraction of time below 20%/30% of the personal open level, i.e., P80/P70), blink rate, blink duration (median, p90, max), closing and reopening velocity (amplitude/velocity ratio), long-closure (microsleep-like) counts, and the EAR distribution quantiles. Self-normalization by personal quantiles is the main fix for eye-size differences and is the core of the adaptation. Fixed-threshold-free blink segmentation can use a per-driver 2-component Gaussian mixture or HMM on normalized EAR.

### Cited Findings
- EAR blink detection works better with a temporal window classifier (about 13 frames) than with a fixed threshold. An HMM variant exists — [Soukupová & Čech](https://vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf); [PMC9044337](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9044337/)
- Shallow blinkers have low PERCLOS, so eye closure can go undetected without personalization — [patent results summary, US 12496005](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12496005)
- Per-driver blink-duration distributions are needed because individual distributions differ — [US5786765A](https://patents.google.com/patent/US5786765A/en)
- Prolonged closure episodes indicate more extreme drowsiness, and mean statistics can hide them — [Frontiers 2017](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2017.00012/pdf)
- Sequential blink features as a drowsiness baseline (UTA-RLDD) — [arXiv 1904.07312](https://arxiv.org/pdf/1904.07312)
- Calibrating each driver's open and closed aperture from their own standard blinks — [Frontiers/related summary, PMC4418540](https://pmc.ncbi.nlm.nih.gov/articles/PMC4418540)

### Inferences
- Window lengths: short (about 2 s) for long-closure events, medium (30 s) for blink statistics, long (60–120 s) for PERCLOS. NTHU-DDD frame rates vary, so convert everything to seconds.
- Model choice for CPU: LightGBM or logistic regression on these features trains in seconds and is easy to make monotone. LightGBM monotone constraints can force "more PERCLOS ⇒ never less drowsy", which is a judge-friendly safety argument. A small 1-D CNN/GRU on normalized EAR is optional, for an ensemble.

### Gaps
- I did not verify the exact PERCLOS definition sources (Wierwille 1994 / Dinges 1998 FHWA report) this session.

---

## Q8. Headroom: how much can adaptation add when the input is only EAR? Plus novel ideas for judges

### Takeaway
Realistic headroom is modest. Threshold personalization gives about 2–3% in the only directly comparable EAR study. Most of the gain will come from **per-driver normalization** (fixing eye-size and offset differences), concentrated on the **worst driver**. Classifier-weight TTA is likely to add little and carries collapse risk. With only 4 drivers in NTHU-DDD, the variance of any measured gain will be large, so report per-driver results and bootstrap confidence intervals, and frame the contribution as *safety with non-negative gain*, not large accuracy jumps.

### Cited Findings
- Personalized EAR/MAR thresholds gave +2–3% over fixed thresholds — [arXiv 2604.22479](https://arxiv.org/pdf/2604.22479)
- The best EEG online TTA for drowsiness gave +11.73 F1 over the best TTA baseline (a different modality with much larger between-subject shift) — [arXiv 2511.22030](https://arxiv.org/abs/2511.22030v1)
- Most TTA methods eventually underperform the non-adapted model over long horizons — [RDumb](https://arxiv.org/abs/2306.05401v2)
- EAR is viewpoint-sensitive (higher variance than ELA), which limits the achievable ceiling of any EAR-only system — [arXiv 2511.19519](https://arxiv.org/html/2511.19519v1)
- NTHU-DDD and other datasets vary in frame rate and annotation quality — [arXiv 2511.19519](https://arxiv.org/html/2511.19519v1)

### Inferences: novel and creative ideas to impress judges (all CPU-feasible)
1. **"Ratchet" baseline with an asymmetric Kalman gain:** fast to rise and slow to fall, with a hierarchical-prior floor. Show a plot in the "starting drowsy" and "long repeated drowsiness" scenarios where the naive baseline sinks and the ratchet does not.
2. **Drowsiness-invariant calibration signal:** calibrate on the *open-eye ceiling between blinks* and on blink *amplitude*, which drowsiness affects much less than closure duration and PERCLOS. The detector then keys on the drowsiness-sensitive features. This makes calibration and detection use different statistics, so self-calibration cannot absorb the drowsy signal.
3. **Affine-quantile driver-switch test plus profile bank (Wasserstein matching):** separates "new driver" from "getting drowsy" and warm-starts returning drivers.
4. **OR-gated dual model (frozen anchor ∨ adapted):** a provable "adaptation never removes an alarm the anchor would raise", so unsafe adaptation is 0 by construction. Report the adaptation gain as the reduction in false alarms only.
5. **Positive-only (alert-only) adaptation:** learn a personal "normal" density (e.g., an online GMM of feature vectors from confidently alert windows) and use its log-likelihood as an extra anomaly feature. Drowsy windows are never admitted.
6. **Online-label-shift monitor as an early-warning feature:** an EM or OGD estimate of the drowsy prior over the last N minutes (Wu et al. 2021) is surfaced as a "fatigue trend" rather than corrected away.
7. **Conformal three-state output** (OK / UNCERTAIN-ALERT / ALARM) using class-conditional ACI, with missing-data rate driving set width.
8. **Self-auditing rollback with a source replay buffer**, and a logged "adaptation ledger" (every parameter change, its trigger, and the guardrail status) that is easy to show judges.
9. **Simulation harness for the scenarios:** synthesize test streams by concatenating NTHU sequences (driver switch, returning driver), applying an affine EAR transform (eye size), adding Gaussian or impulse noise, random masking (missing data), and slow ramps (drift). Report per-scenario metrics and worst-driver results with bootstrap confidence intervals.
10. **Monotone-constrained LightGBM** on PERCLOS and long-closure features as an interpretable, safety-justified base model.

### Gaps
- No published EAR-only, subject-independent NTHU-DDD numbers were found to anchor an absolute ceiling estimate. Teams should measure a leave-one-driver-out baseline first (4 folds) and report adaptation gain relative to it.
- With 4 drivers, any claim of statistically significant adaptation gain is doubtful. This should be stated openly.
