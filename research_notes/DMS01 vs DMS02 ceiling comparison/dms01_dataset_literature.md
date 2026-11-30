# DMS-01 EAR dataset (ajayioo/tut_fsati_fatigue_data) and NTHU-DDD: provenance, published results, pitfalls, achievable ceiling

Local verification numbers below ("[local check]") were computed by me on /run/media/mahdi/dev/kitonext/data/dms01/eye_features.csv (65,929 rows), with pandas/scikit-learn, for reproducibility by the report writer. All other claims carry a source URL.

## 1. Provenance of the repo and what its authors reported

### Takeaway
The repo is the data/code release for Ajayi, Kurien, Djouani & Dieng, "A Subject-Independent Temporal Framework for Behavioural Eye-Based Driver Drowsiness Detection", *Sensors* 26(19):6193 (published 30 Sep 2026; F'SATI / Tshwane University of Technology). On exactly this CSV, under leave-one-driver-out (LODO), their best model (Random Forest on 30-frame EAR windows) reached only accuracy 0.556, AUROC 0.626 ± 0.107 and recall 0.701 ± 0.173. That accuracy is barely above an always-drowsy baseline (0.530 fold mean). The authors say explicitly that the data does not support strong claims of detection capability.

### Cited Findings
- Repo contents (no README). Files: EAR extraction notebooks (`ear_image_process_function.ipynb`, `perclos_batch_process_image.ipynb`), `EAR_threshold_sensitivity_RF_T30_LODO.ipynb`, `rf_controlled_baseline.ipynb`, two LSTM notebooks, `Fatigue_Behavioral_Clean_Rerun*.ipynb`, `fatigue_behavioral_clean_rerun.py`, and two docx appendices. It also holds spreadsheets from a separate systematic literature review: `model_performance_summary_table.xlsx` is a 78-paper extraction table (authors, modality, model, accuracy), not results on this CSV. The repo description is "contains fatigue data used by TUT FSATI Research Team". Created 2025-05-30, last pushed 2026-09-23. — [GitHub API](https://api.github.com/repos/ajayioo/tut_fsati_fatigue_data/contents)
- Paper: authors Olusola Olajide Ajayi, Anish Mathew Kurien, Karim Djouani, Lamine Dieng (F'SATI, Tshwane Univ. of Technology; LISSI, Univ. Paris-Est Créteil; MAST, Univ. Gustave Eiffel); *Sensors* 2026, 26(19):6193, doi:10.3390/s26196193. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13667639/), [MDPI](https://www.mdpi.com/1424-8220/26/19/6193)
- **EAR extraction**: MediaPipe FaceMesh with `static_image_mode=True` (each frame processed independently, so no tracking or temporal smoothing). Left-eye landmarks [33,160,158,133,153,144] and right-eye [263,387,385,362,380,373]. Landmarks are rounded to integer pixels before distances are computed. Standard Soukupová EAR = (|p2−p6|+|p3−p5|)/(2|p1−p4|), averaged over both eyes. Frames with no detected face were skipped. — [ear_image_process_function.ipynb](https://github.com/ajayioo/tut_fsati_fatigue_data/blob/main/ear_image_process_function.ipynb), [perclos_batch_process_image.ipynb](https://github.com/ajayioo/tut_fsati_fatigue_data/blob/main/perclos_batch_process_image.ipynb)
- **Source images**: the extraction script reads `dataset/NTHU-DDD/train_data/{drowsy,notdrowsy}/*.jpg`. Labels come from the folder name (1 = drowsy), so they are inherited, not derived from EAR. — [perclos_batch_process_image.ipynb](https://github.com/ajayioo/tut_fsati_fatigue_data/blob/main/perclos_batch_process_image.ipynb); [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13667639/) ("labels inherited from the drowsy and non-drowsy categories of the source subset")
- Appendix I gives the input as 66,521 pre-extracted frames (36,030 drowsy / 30,491 not drowsy), with FaceMesh at 468 landmarks. It describes the original videos as "30–40 seconds each, 30 FPS" and the dataset as 36 participants. — [Appendix I docx](https://github.com/ajayioo/tut_fsati_fatigue_data/blob/main/Appendix%20I_drowsy_dataset_image_processing.docx). The same 66,521 = 36,030 + 30,491 split is described elsewhere as a circulating frame-level version of NTHU-DDD (per [search summary of literature](https://www.emergentmind.com/topics/nthu-driver-drowsiness-detection-dataset-nthu-ddd); I could not open the page to confirm).
- The paper states the downloaded subset contained only drivers 001, 002, 005, 006 ("subjects 003 and 004 were absent"): 65,929 frames in 27 streams at a nominal 30 fps, from daytime glasses/no-glasses recordings. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13667639/)
- **Protocol**: LODO with 4 folds; stream-disjoint internal validation (~15%); MinMaxScaler fit on training only; windows of T = 10/20/30 frames, stride 1, labelled by the last frame. Features: EAR, 5-frame rolling mean, ΔEAR, and eye_closed = EAR < 0.21. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13667639/), [fatigue_behavioral_clean_rerun.py](https://github.com/ajayioo/tut_fsati_fatigue_data/blob/main/fatigue_behavioral_clean_rerun.py)
- **Headline results (mean ± SD over 4 LODO folds)**: — [PMC Table 6/10](https://pmc.ncbi.nlm.nih.gov/articles/PMC13667639/)
  - RF T=30: Acc 0.556±0.012, Precision(drowsy) 0.577±0.069, Recall(drowsy) 0.701±0.173, F1 0.618±0.025, AUROC 0.626±0.107, AUPRC 0.663±0.062.
  - Logistic Regression T=30: Acc 0.574±0.076, Recall 0.591±0.247, F1 0.578, AUROC 0.647±0.135, the best AUROC in the table.
  - LSTM T=30: Acc 0.502, AUROC 0.643. BiLSTM T=30: Acc 0.504, AUROC 0.645. Over 3 seeds both have AUROC 0.646 and accuracy about 0.505, so the deep models are no better than LR/RF.
  - At T=10, AUROC is 0.595 (RF) to 0.633 (LR). Longer windows help a little.
- **Controlled RF ablation** (Table 8): single-frame raw EAR gives AUROC 0.532±0.030; single-frame engineered features 0.561; T=30 raw EAR 0.624; T=30 engineered 0.626. Nearly all the gain comes from temporal context; the engineered features add almost nothing. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13667639/), [rf_controlled_baseline.ipynb](https://github.com/ajayioo/tut_fsati_fatigue_data/blob/main/rf_controlled_baseline.ipynb)
- **Per held-out driver (RF T=30)**: — [PMC Table 9](https://pmc.ncbi.nlm.nih.gov/articles/PMC13667639/)

  | Driver | Acc | Always-drowsy Acc | Recall | AUROC |
  |---|---|---|---|---|
  | 001 | 0.564 | 0.513 | 0.704 | 0.589 |
  | 002 | 0.538 | 0.582 | 0.557 | 0.540 |
  | 005 | 0.560 | 0.603 | 0.599 | 0.594 |
  | 006 | 0.561 | 0.420 | 0.943 | 0.783 |

  For drivers 002 and 005 the model is below the trivial always-drowsy baseline.
- Pooled RF confusion matrix: 23,092 TP, 12,931 FN, 16,059 FP, 13,064 TN. About 55% of non-drowsy windows are flagged as drowsy, which means a false-alarm rate of roughly 0.55 at recall of about 0.64. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13667639/)
- **EAR threshold sensitivity** (0.19–0.23) changes nothing: AUROC stays at 0.625–0.627. — [PMC Table 11](https://pmc.ncbi.nlm.nih.gov/articles/PMC13667639/), [EAR_threshold_sensitivity_RF_T30_LODO.ipynb](https://github.com/ajayioo/tut_fsati_fatigue_data/blob/main/EAR_threshold_sensitivity_RF_T30_LODO.ipynb)
- **Earlier leaky version**: `LSTM EAR Sequence Model Codes.ipynb` sorts the whole CSV by image_name and builds 10-frame windows across stream boundaries. It then uses a random 70/30 `train_test_split`, so overlapping windows from the same driver end up in both train and test. Even so it got only accuracy 0.64 (drowsy recall 0.88, non-drowsy recall 0.36). The "Clean Rerun" and the paper replace it with LODO "for Reviewer 2". — [LSTM EAR Sequence Model Codes.ipynb](https://github.com/ajayioo/tut_fsati_fatigue_data/blob/main/LSTM%20EAR%20Sequence%20Model%20Codes.ipynb), [Fatigue_Behavioral_Clean_Rerun_for_Reviewer2_Comment.ipynb](https://github.com/ajayioo/tut_fsati_fatigue_data/blob/main/Fatigue_Behavioral_Clean_Rerun_for_Reviewer2_Comment.ipynb)
- Authors' stated limitations: four drivers, and overlapping windows do not add independent participants. They say "the four-driver dataset and the available behavioural features do not support strong claims regarding practical detection capability", that eye features alone may not characterise all manifestations of fatigue, and that how the source labels were assigned is not described. — [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13667639/)

### Inferences
- Our quick LODO gradient boosting (AUROC 0.58–0.81 per driver) matches the published per-driver AUROCs (0.54–0.78). It sits at or slightly above the published ceiling for static, cross-driver EAR models. Static cross-driver performance of about 0.63 mean AUROC is the "static model" reference that the adaptation-gain metric will be measured against.
- The best results come from the simplest models (LR/RF). The bottleneck is the information in EAR together with the labels, not model capacity.

### Gaps
- I could not read the paper's final section (text truncated after about 100k characters), so other stated limitations may be missing.
- The exact origin of the "train_data/drowsy|notdrowsy" frame dump is not named in the repo or the visible paper text. It is probably a Kaggle re-upload of NTHU-DDD frames, but I did not confirm this.

## 2. NTHU-DDD: original structure, splits, frame rate; which subset this is

### Takeaway
NTHU-DDD has 36 subjects: 18 in training, 4 in evaluation, and a test set that was never released. Videos are 640×480 IR at 30 fps, recorded in 5 glasses/illumination conditions × 4 behaviours, with frame-level annotation files for drowsiness, eyes, head and mouth. The DMS-01 CSV contains only daytime glasses/noglasses footage from 4 of the 18 training subjects (001, 002, 005, 006), with only the binary drowsiness label. Subject 006 has only 3 glasses streams. The frames are contiguous at 30 fps with no subsampling; every gap is a face-detection failure.

### Cited Findings
- 36 subjects of different ethnicities, filmed while playing a driving game and pretending drowsiness, under different illumination and glasses scenarios. Recorded with an infrared camera at 30 fps. The training set (18 subjects) and evaluation set (4 subjects) were published; the challenge test set is not available. — [Ekin et al., LSTM-AE, arXiv 2209.05269](https://arxiv.org/pdf/2209.05269)
- Five scenarios: glasses, no glasses, glasses at night, no glasses at night, sunglasses. The training set has 18 volunteers (10 men, 8 women), each acting "four different states in every scenario". The evaluation set has 4 volunteers (2 men, 2 women). Non-sleepy videos contain only the normal state; sleepy videos combine normal and drowsy. "Blinking with nodding and yawning videos only record drowsy eyes and mouth respectively". There are four annotation files per video: drowsiness {normal, drowsy}, eyes {normal, sleepy}, head {normal, nodding, looking aside}, mouth {normal, yawning, talking & laughing}. — [Lyu et al., Long-term Multi-granularity Deep Framework, arXiv 1801.02325](https://arxiv.org/pdf/1801.02325)
- Video resolution 640×480 AVI. Frame-level drowsiness annotation for all videos. The evaluation set has 4 subject folders × 5 scenario videos with annotation files. The training set has 18 subject folders, each with four behaviour scenarios. — [Yu et al., Condition-Adaptive Representation Learning, arXiv 1910.09722](https://arxiv.org/pdf/1910.09722)
- Dataset introduced for the ACCV 2016 workshop challenge. Source paper: Weng, Lai & Lai, "Driver Drowsiness Detection via a Hierarchical Temporal Deep Belief Network", ACCV 2016 Workshops, LNCS 10118 (doi 10.1007/978-3-319-54526-4_9). It originates from C.-H. Weng's 2014 NTHU master's thesis. — [unpaywall/Springer DOI](https://unpaywall.org/10.1007%2F978-3-319-54526-4_9), [NTHU thesis record](https://etd.lib.nthu.edu.tw/detail/66b08d5b17cd30bb4cf1b1c877423ede)
- The training portion is described as 360 videos (722,223 frames). — [search summary of literature, emergentmind](https://www.emergentmind.com/topics/nthu-driver-drowsiness-detection-dataset-nthu-ddd) (secondary; page not opened)
- **[local check] Subset composition.**
  - Streams present: 001 ×8, 002 ×8, 005 ×8, 006 ×3 (glasses: nonsleepy, sleepy, slowBlink), for 27 in total.
  - Missing: 006-glasses-yawning and all four 006-noglasses streams. There are no night or sunglasses streams, which matches the paper's "daytime glasses and no-glasses".
  - Frame numbers start at 0 in every stream and are nearly contiguous. The total number of frame-index gaps is exactly 592, which equals 66,521 − 65,929: the 592 frames dropped for failed face detection. So there is no temporal subsampling.
  - The largest gap is 322 missing frames in 002-noglasses-nonsleepy.
- **[local check] Stream lengths at 30 fps.**
  - nonsleepyCombination: 2,357–3,302 frames (about 79–110 s)
  - sleepyCombination: 2,657–3,192 frames (about 89–106 s)
  - slowBlinkWithNodding: 1,022–2,253 frames (about 34–75 s)
  - yawning: 1,771–2,640 frames (about 59–88 s)
  
  This contradicts Appendix I's "30–40 seconds each".
- **[local check] Labels per stream.**
  - Every nonsleepyCombination stream is 100% label 0, except 005-glasses-nonsleepy at 3.1% label 1, which has 2 switches.
  - All other streams are 54–92% label 1, except 006-glasses-slowBlink at 19%.
  - Every mixed stream starts in label 0 (first drowsy frame at 4–31% of stream length) and then mostly stays drowsy: sleepy streams have 1–3 switches, yawning/slowBlink streams 1–9.
  - Class balance is 54.6% drowsy. Driver 006 is the only driver with more non-drowsy than drowsy frames.

### Inferences
- This is a tiny slice of NTHU-DDD: 4 of 36 subjects, about 2 of 5 conditions, and only the "drowsiness" annotation. The original eye-state annotation file, which would let one separate "eyes sleepy" frames from "yawning/nodding" frames, is not in the CSV.
- Since all frames are 30 fps and contiguous, time-based features (blink duration in frames, PERCLOS over N seconds) are valid with frame count / 30 = seconds. Gaps up to 322 frames do exist, though, so code should check frame_idx differences rather than assume contiguity.

### Gaps
- I did not find a primary source for night-video frame rate (some reports suggest 15 fps at night). It is irrelevant here because the subset is daytime only.
- I could not open the Weng et al. paper or thesis results section to get the official HTDBN score or the official split document. The "14 test subjects" figure is inferred (36 − 18 − 4), not sourced.

## 3. Published EAR/eye-feature-only vs. visual CNN results on NTHU-DDD

### Takeaway
On NTHU-DDD, the only subject-independent, EAR-only result is the Ajayi et al. paper itself, at AUROC about 0.63. Full-face CNN/LSTM models evaluated on the official (subject-disjoint) evaluation set reach about 73–90% accuracy and AUC about 0.82–0.87. Those models use mouth and head cues and the full image; EAR alone cannot. Reports of 97–99% almost always come from random frame splits that leak subjects. On a realistic (non-acted) dataset, subject-independent blink-feature models reach only about 65% (3-class).

### Cited Findings
- On the official NTHU-DDD evaluation set (4 unseen subjects), full-face deep models score:
  - Yu et al. 3D-DCNN: 72.60%
  - Park et al. DDD network + SVM: 73.06%
  - MSTN (CNN+LSTM): 85.52%
  - Lyu et al. MCNN+LSTMs: 90.05% (after relabelling the training data as FI-DDD)
  
  — [arXiv 1801.02325 Table III](https://arxiv.org/pdf/1801.02325)
- Condition-adaptive representation learning on the evaluation set averages 0.762 accuracy (drowsy F 0.765). Baselines on the same set: LeNet 0.601, AlexNet 0.659, VGG-FaceNet 0.678, LRCN 0.629, FlowImageNet 0.615, DDD-FFA 0.708, DDD-IAA 0.730. Per-condition accuracy ranges from 0.734 (night glasses) to 0.796 (day bare face). — [arXiv 1910.09722 Table III](https://arxiv.org/pdf/1910.09722)
- LSTM autoencoder (anomaly detection, ResNet-34 features, subject-disjoint 12/6 training/validation and the 4-subject evaluation set as test): AUC 0.8740, accuracy 81.79%. The supervised baseline [10] gets AUC 0.8169, accuracy 74.32%. — [arXiv 2209.05269](https://arxiv.org/pdf/2209.05269)
- EAR-only, subject-independent (LODO, 4 drivers): AUROC 0.626 (RF T=30) and best 0.647 (LR T=30). — [PMC13667639](https://pmc.ncbi.nlm.nih.gov/articles/PMC13667639/)
- Very high reported NTHU-DDD figures (for example 97.8% accuracy, AUC 0.985 claimed as subject-independent 5-fold; 99.6% CNN test accuracy) exist. Search summaries flag that many NTHU-DDD papers do not state whether splits are subject-disjoint, and that clip-level random splitting allows memorisation of subject identity. — [WebSearch summary of NTHU-DDD literature](https://www.emergentmind.com/topics/nthu-driver-drowsiness-detection-dataset-nthu-ddd); [arXiv 2511.12438](https://arxiv.org/pdf/2511.12438) (99.6% claim; protocol not verified)
- Realistic contrast: UTA-RLDD (60 subjects, genuine rather than acted drowsiness, self-recorded) with blink-feature HM-LSTM in subject-disjoint 5-fold CV gives a 3-class baseline of about 65.2% (as cited by a follow-up). The original paper reports human judges below 60%. — [Ghoddoosian et al. CVPRW 2019, arXiv 1904.07312](https://arxiv.org/pdf/1904.07312); [follow-up citing 65.2%, arXiv 2511.19519](https://arxiv.org/pdf/2511.19519)
- PERCLOS/blink-based NTHU-DDD figures: a blink-feature RF reports 93.22% accuracy, but its protocol (subject independence) is not stated in the snippet. A reported 99.78% is blink detection accuracy, not drowsiness classification. — [search summary; arXiv 2407.02222 "Detecting Driver Fatigue With Eye Blink Behavior"](https://arxiv.org/pdf/2407.02222) (not opened; treat as unverified)

### Inferences
- The gap between about 0.63 AUROC (EAR-only) and about 0.85 AUC (full-face, subject-disjoint) is mostly label content the eyes cannot see (yawning, nodding; see section 4), plus mouth and head features. Any DMS-01 claim well above about 0.70 cross-driver AUROC from EAR alone should be checked for leakage.
- PERCLOS-style aggregation is not a strong cue on this subset (see the local check in section 4), unlike in classical long-duration fatigue studies.

### Gaps
- I found no peer-reviewed, subject-independent PERCLOS-only or blink-rate-only drowsiness result on NTHU-DDD apart from Ajayi et al.
- The official HTDBN (Weng 2016) metric was not retrieved.

## 4. Known pitfalls: labels, yawning/nodding, glasses, leakage, acted drowsiness

### Takeaway
The labels are scenario- and segment-level, acted, and long-memory. "Drowsy" covers yawning and nodding segments in which the eyes are open. The stream name alone separates the classes with AUROC 0.84, and the image_name contains the label as text. Glasses shift EAR systematically. Single-frame EAR has pooled AUROC 0.59, and PERCLOS on this data is uninformative (AUROC about 0.48). Each stream starts alert and then turns drowsy, so within-stream, relative-to-start methods look much better (median AUROC 0.80) than cross-driver ones. That is the main lever for a self-calibrating approach, but it is also a data artefact.

### Cited Findings
- **Long-memory labels**: NTHU-DDD labels "are long-term memory, which means that the states of a frame may depend on the frames in the previous several seconds". A driver keeps a "drowsy" label for seconds after recovering, and labels "are unable to locate the drowsy states with high precision in temporal dimension". Lyu et al. relabelled the data with 0.5 s (15-frame) latency as FI-DDD. — [arXiv 1801.02325](https://arxiv.org/pdf/1801.02325)
- **Yawning and nodding scenarios** "only record drowsy eyes and mouth respectively". Drowsiness labels in those videos reflect mouth and head events, with separate eye/head/mouth annotation files. — [arXiv 1801.02325](https://arxiv.org/pdf/1801.02325)
- **Acted drowsiness**: subjects play a driving game "while pretending drowsy". — [arXiv 2209.05269](https://arxiv.org/pdf/2209.05269). Realistic-dataset work argues acted datasets favour extreme, easy signs (yawning, nodding), unlike real early drowsiness. — [arXiv 1904.07312](https://arxiv.org/pdf/1904.07312)
- **Clip-label ambiguity**: papers label clips by middle frame, majority, or (often) an unreported rule, which changes the results. — [arXiv 2209.05269](https://arxiv.org/pdf/2209.05269)
- **Label leakage in the filename**: image names end in `_drowsy.jpg` / `_notdrowsy.jpg`, and that token matches the label exactly (100%) [local check]. The repo's parsers strip it when building stream IDs. — [Clean Rerun notebook](https://github.com/ajayioo/tut_fsati_fatigue_data/blob/main/Fatigue_Behavioral_Clean_Rerun.ipynb)
- **[local check] Leakage via scenario and frame index.**
  - Scenario ≠ nonsleepyCombination alone gives AUROC 0.837.
  - Raw frame index gives AUROC 0.591, and relative position within the stream gives 0.643, because drowsy segments always come after an initial alert segment.
- **[local check] EAR separability.**
  - Pooled single-frame −EAR gives AUROC 0.588. Per driver: 001 0.571, 002 0.556, 005 0.595, 006 0.740.
  - Per driver × glasses it ranges from 0.485 (001 glasses) to 0.740 (006 glasses).
  - Normalising EAR by each driver's alert-scenario median (an oracle calibration) barely helps: AUROC 0.589.
- **[local check] PERCLOS fails here.**
  - Rolling fraction of frames with EAR < 0.21 over 1/5/15/30 s windows gives AUROC 0.489 / 0.473 / 0.477 / 0.494. That is at or below chance.
  - Rolling mean EAR over the same windows gives 0.60–0.63.
  - The fraction of frames with EAR < 0.21 is 10.9% in alert nonsleepy streams and 11.4% in drowsy-labelled sleepyCombination frames. Closure frequency barely differs.
- **[local check] Yawning and nodding are weak for EAR.** Median EAR is 0.282 (alert) vs 0.273 (drowsy) in yawning streams, with closed fractions of 1.6% vs 4.4%. In slowBlinkWithNodding streams it is 0.285 vs 0.268. About 27% of all drowsy-labelled frames (8,862 of 36,023) come from yawning streams.
- **[local check] Glasses effect.**
  - Median EAR is 0.276 with glasses vs 0.253 without. The fraction of frames below 0.21 is 2.1% with glasses vs 18.9% without.
  - Driver 002 without glasses has median EAR 0.206, so a fixed 0.21 threshold flags them as "closed" about half the time even when alert.
  - Glasses streams for driver 001 have AUROC 0.485, which is uninformative.
- **[local check] Within-stream, relative-to-start separability is much higher but inconsistent.**
  - In the 21 mixed streams, the median within-stream AUROC of −EAR is 0.69, and 0.80 for −(90-frame mean EAR).
  - The range is wide: 0.17–0.998 for the 90-frame mean. Five streams are inverted (AUROC < 0.5): 001-glasses-sleepy 0.36, 002-glasses-slowBlink 0.41, 002-glasses-yawning 0.24, 002-noglasses-sleepy 0.30, 005-glasses-nonsleepy 0.17.
- EAR property: "partially person and head pose insensitive", with "a small variance among individuals" for the open eye. It "may lose discriminability for out of plane rotations", which matters for nodding. Soukupová & Čech note "a fixed blink duration for all subjects was assumed, although everyone's blink lasts differently. The results could be improved by an adaptive approach". — [Soukupová & Čech, CVWW 2016](https://vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf)
- The integer-pixel rounding of landmarks before computing EAR (see `process_image`) adds quantisation noise to small eye openings. — [ear_image_process_function.ipynb](https://github.com/ajayioo/tut_fsati_fatigue_data/blob/main/ear_image_process_function.ipynb)

### Inferences
- **Recall ceiling.** About a quarter of drowsy frames (yawning) plus much of the nodding segments carry little EAR signal. Reaching high drowsiness recall at a low false-alarm rate from EAR alone is not feasible. Expect a trade-off near the published pooled point (recall about 0.64 at FAR about 0.55), or a modest improvement with per-driver adaptation.
- **Inherited timing error.** The long-memory, lagged labels put an irreducible error at every switch: frames labelled drowsy several seconds after the eyes recover, and onset labels that lead or lag the eye behaviour.
- **Starts-alert artefact.** In this data every stream begins alert. An adaptive method that baselines on the early frames will look very good offline: within-stream AUROC about 0.8 vs about 0.6 cross-driver. Yet the challenge rules forbid assuming the driver starts alert. Evaluation should test streams that begin drowsy, for example by cropping or reversing streams, or by starting at a sleepy segment. Otherwise "adaptation gain" mostly measures this artefact.
- **"Unsafe adaptation" is a real risk here.** Drowsy segments make up 55–92% of the sleepy/yawning/slowBlink streams and last for minutes. An unsupervised baseline tracker such as a running EAR median will drift toward drowsy behaviour within tens of seconds unless updates are gated, for example by updating only on high-EAR or high-confidence-alert frames, or by using slow and asymmetric update rates.
- **Glasses as a condition.** Glasses-on/off changes the EAR level more than drowsiness does for some drivers. A per-condition baseline (or detecting a level shift as a context change rather than drowsiness) is needed, and glasses/noglasses should be treated as different "sessions" of the same driver.
- **Leak-free features.** Valid features are EAR-only time series within a stream. Scenario, frame index, position in stream and the filename label token must be excluded; any model using them inflates results (scenario alone gives AUROC 0.84).

### Gaps
- I did not verify a frame-level eye-state ("eyes sleepy") annotation for these specific streams, which would give the true EAR-addressable fraction of drowsy frames. The CSV lacks it, and the original annotation files were not downloaded (by constraint).

## 5. Per-driver EAR baselines, adaptive/personalised thresholds

### Takeaway
The literature broadly agrees that fixed EAR thresholds generalise poorly across faces and that per-driver calibration helps. Measured gains are modest: about 1.5–3 percentage points accuracy with a 5-second alert calibration. Those approaches assume an alert calibration period, which DMS-01 forbids. No published work I found does label-free, online, drift-safe EAR adaptation on NTHU-DDD.

### Cited Findings
- Soukupová & Čech (CVWW 2016) define EAR with t = 0.2 thresholding plus an EAR-SVM over a 13-frame window (±6 frames at 30 fps). EAR-SVM beats thresholding on Eyeblink8. They note individual blink patterns differ in speed, squeeze degree and duration (blinks last about 100–400 ms), and suggest an adaptive approach as future work. — [CVWW 2016 paper](https://vision.fe.uni-lj.si/cvww2016/proceedings/papers/05.pdf), [CTU tech report](https://cmp.felk.cvut.cz/ftp/articles/cech/Soukupova-TR-2016-05.pdf)
- Personalised EAR/MAR thresholds: a 5 s calibration (seated, eyes open), with EAR threshold set at 75% of the baseline EAR and MAR at 140%. It improved threshold-based accuracy by about 1.53 pp (EAR) and 1.33 pp (MAR) over population thresholds; another summary says 2–3%. The motivation is that fixed thresholds fail across facial geometry and lighting. — [Ersoy et al., arXiv 2604.22479](https://arxiv.org/pdf/2604.22479) (numbers via secondary summaries; PDF not read)
- An Android drowsiness system likewise uses a 5 s calibration to estimate baseline EAR. — [de Melo et al., SBC ENIAC](https://sol.sbc.org.br/index.php/eniac/article/download/46908/46665/) (from search snippet)
- Other approaches in the literature: "perception-free calibration" of eye open/close thresholds for fatigue monitoring, and an "adaptive Eye Characteristic Ratio". — [ResearchGate: Perception-Free Calibration…](https://www.researchgate.net/publication/365809215_Perception-free_calibration_of_eye_opening_and_closing_threshold_for_driver_fatigue_monitoring), [ResearchGate: Adaptive ECR](https://www.researchgate.net/publication/391471599_Detection_of_Driver_Drowsiness_Using_Adaptive_Eye_Characteristic_Ratio_for_Enhanced_Road_Safety) (titles only; not read)
- A patent on personalised eye-blink detection exists. — [EP4105827A1](https://data.epo.org/gpi/EP4105827A1)

### Inferences
- Per-driver normalisation by an alert-period EAR median gives almost no pooled gain on this CSV (AUROC 0.588 → 0.589, local check). This matches the small published personalisation gains. The larger potential gain is temporal: tracking deviations from the driver's own recent open-eye level, within-stream AUROC about 0.8. That gain depends on the starts-alert structure and on drift-safe updating.
- A realistic target for DMS-01 from EAR only: cross-driver static AUROC about 0.60–0.65. A well-designed adaptive method might plausibly add about +0.05–0.15 AUROC on sleepy/slowBlink streams, with little gain on yawning streams. Recall at an acceptable false-alarm rate will stay limited by the yawning/nodding frames and by label lag. These are inferences from the local checks, not published numbers.

### Gaps
- I found no published online, unsupervised, drift-guarded EAR adaptation evaluated subject-independently on NTHU-DDD, and no published "unsafe adaptation" style metric.
- The full Ersoy et al. preprint was not read, so its numbers are from secondary summaries.
