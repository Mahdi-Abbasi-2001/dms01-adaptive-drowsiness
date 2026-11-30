# DMS-01 progress (updated 2026-11-30, 18:20 GMT)

Deadline: 08:00 Tehran time, 12 Azar 1405 (3 Dec 2026, 04:30 GMT).

## Done: ready to submit
- Full evaluation (k=3, pairs k=3) in `results/full/`. Took 21 min.
- Self-tests pass (`results/full/selftest.txt`).
- Final model `models/dms01_system.pkl` (k=3, 26.6 MB).
- Demo `demo/dms01_replay.html` (23 sessions, 10 MB, self-contained).
- Report `report/DMS01_technical_report.docx` and `.pdf`, built by `report/build_report.py`.
- Upload package `submission/DMS01_submission.zip` (3.5 MB). Contains code, report, demo and result CSVs; no data, model pickle or prediction pickles.

## Remaining (user)
- Fill in the team name: `TEAM` in `report/build_report.py`, then rerun `python3 report/build_report.py results/full` and rezip.
- Optional: add `models/dms01_system.pkl` to the zip if the upload size allows.

## Optional improvements, if time allows
- D02 weakness: a stronger early-session prior (for example raise `n0` in `CalParams`), then rerun the full evaluation and report.
- Persian summary for the defence session (13–18 Azar).

## 18:20 update
- The demo now shows animated eyes drawn from 30 fps EAR, plus an alarm banner and sound.
- Added a warm-up alarm rule (`DecisionParams.warm_k`, learned on out-of-fold data; the learned k was 0, 0, 0.05 and 0.3 per fold, and 0 for the final model).
- `results/full` is the new official run; `results/full_v1` is the previous one.
- D01 adaptive results: AUROC 0.831, recall 0.931, FAR 0.466, macro-F1 0.723.
- Open question to the user: keep k as learned (mostly inactive) or fix it by design?

## 18:50 update: two-level warnings
- Level 1 "CHECK DRIVER" is the official warning metric. Level 2 "ALARM" requires the model's risk plus eye evidence (fixed domain rules), or a microsleep (`DecisionParams.eye_gate` and `ev_*` / `micro_*`).
- `results/full` = this run; `full_v2` = warm-up run; `full_v1` = first run.
- D01 adaptive results:
  - Level 1: recall 0.967, FAR 0.578, macro-F1 0.673.
  - Level 2: FAR 0.150, precision 0.772.
  - AUROC 0.831.
- Animations rechecked: level-2 alarms now happen when the eyes are visibly narrowed (0.76–0.87 of the driver's open level).

## 20:30 update
- Live page: persistent self-calibration (`CalibratorState`, identical to batch), a "what it learned about your eyes" panel, and a with/without-adaptation comparison.
- Incremental live inference (tail features): 131 ms per 0.5 s update, results identical to batch (difference 0).
- Replay page: intro panel and session picker grouped by scenario.
- Report section 7 "From prototype to vehicle" (Table 6).

## 21:30 update
- Added a sustained-narrowing alarm path (2 s median opening ≤ 65% of the open level for 5 s) after the live test.
- `results/full` = this run (`full_v3` = previous).
- D01 adaptive results:
  - Level 1: recall 0.974, FAR 0.590.
  - Level 2: FAR 0.162, precision 0.764.
  - AUROC 0.831.
- Live page: learning-phase indicator, low frame-rate guard (<15 fps), sustained-narrowing status.

## 22:05 update
- The closed-eye level now comes from blink bottoms (fixes rare blinkers).
- D01 adaptive: AUROC 0.840, worst driver 0.786; level-1 FAR 0.636, macro-F1 0.632; level-2 FAR 0.189.
- The user prefers real-world behaviour over headline numbers. `results/full_v4` = previous run.
- Web app reworked: overview, replay and live pages, shared design (`demo/assets/app.css`, `app.js`), bundled MediaPipe and Plotly.
- `app_server.py` (multi-session, `/api/health`), Dockerfile, `requirements*.txt`.
- `live_server.py` was removed; use `app_server.py`.
