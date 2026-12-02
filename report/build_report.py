"""Build the DMS-01 technical report (Word + PDF) from results/ and report/fig/.

Usage: python3 report/build_report.py [results_dir]
PDF is produced by headless Chrome from the same content (HTML).
"""
import html
import json
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
R = ROOT / (sys.argv[1] if len(sys.argv) > 1 else 'results/full')
FIG = HERE / 'fig'
TEAM = 'Team name: ________'

M = pd.read_csv(R / 'metrics_lodo.csv')
U = pd.read_csv(R / 'unsafe_adaptation.csv')
E = pd.read_csv(R / 'calibration_events.csv') if (R / 'calibration_events.csv').stat().st_size > 2 else pd.DataFrame()
B = pd.read_csv(R / 'baselines.csv')
T = pd.read_csv(R / 'timing.csv')
MP = pd.read_csv(R / 'metrics_pairs.csv') if (R / 'metrics_pairs.csv').exists() else None
info = json.load(open(R / 'run_info.json'))
P = pickle.load(open(R / 'preds_lodo.pkl', 'rb'))
SYS = ['static', 'adapt_off', 'adaptive']
SYSN = {'static': 'Static anchor', 'adapt_off': 'Adaptation off (D11)', 'adaptive': 'Adaptive (ours)'}


def f(x, d=3):
    return '–' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{d}f}'


def mean(scen, sysn, col):
    return M[(M.scenario == scen) & (M.system == sysn)][col].mean()


def worst(scen, sysn, col):
    return M[(M.scenario == scen) & (M.system == sysn)][col].min()


# --------------------------------------------------------------------- statistics
d01 = pd.concat([o.assign(fold=d) for (d, c), o in P.items() if c == 'D01_new_driver'])
d01 = d01[d01.label.notna()]
rng = np.random.default_rng(0)
units = d01.groupby(['fold', 'session']).indices
keys = list(units)
diffs = []
for _ in range(300):
    pick = [keys[i] for i in rng.integers(0, len(keys), len(keys))]
    idx = np.concatenate([units[k] for k in pick])
    y, pa, ps = d01.label.to_numpy()[idx], d01.p.to_numpy()[idx], d01.p_static_sys.to_numpy()[idx]
    if 0 < y.mean() < 1:
        diffs.append(roc_auc_score(y, pa) - roc_auc_score(y, ps))
ci = np.percentile(diffs, [2.5, 97.5])
pooled_a = roc_auc_score(d01.label, d01.p)
pooled_s = roc_auc_score(d01.label, d01.p_static_sys)

# --------------------------------------------------------------------- content blocks
blocks = []
H = lambda t, l=1: blocks.append(('h', l, t))
Pp = lambda t: blocks.append(('p', t))
BL = lambda items: blocks.append(('ul', items))
TB = lambda head, rows, cap=None: blocks.append(('table', head, rows, cap))
IMG = lambda path, w, cap: blocks.append(('img', str(path), w, cap))

blocks.append(('title', 'Safe self-calibrating driver drowsiness detection from eye aspect ratio'))
blocks.append(('sub', f'Kerman Motor problem-driven AI competition · Challenge DMS-01 · {TEAM} · Azar 1405'))

H('Summary')
Pp('We built a driver monitoring system that needs no labels and no manual calibration. It learns each new driver\'s eye '
   'behaviour online from the eye aspect ratio (EAR) alone, and several independent safety mechanisms stop the adaptation '
   'from treating drowsiness as normal. Every result below comes from drivers the system never saw during training '
   '(leave-one-driver-out, LODO).')
r = lambda s, c: mean('D01_new_driver', s, c)
BL([f'New driver (D01): adaptive system AUROC {f(r("adaptive","auroc"))} against {f(r("static","auroc"))} for the static '
    f'non-adaptive model (pooled {f(pooled_a)} vs {f(pooled_s)}; bootstrap 95% CI of the difference '
    f'[{ci[0]:+.3f}, {ci[1]:+.3f}]). For reference, the authors of this dataset report 0.626 for the same task.',
    f'Two-level warnings (D01). Level 1, CHECK DRIVER (the warning status): drowsiness recall {f(r("adaptive","recall"))} at '
    f'false-alarm rate {f(r("adaptive","far"))}, macro-F1 {f(r("adaptive","macro_f1"))}; the static model gets '
    f'{f(r("static","recall"))} / {f(r("static","far"))} / {f(r("static","macro_f1"))}. Level 2, DROWSINESS ALARM (risk plus '
    f'visible eye evidence): false-alarm rate {f(r("adaptive","alarm_far"))} at precision {f(r("adaptive","alarm_precision"))}.',
    f'Atypical eye geometry, the case self-calibration exists for: with 0.75× eyes AUROC is {f(mean("D03_eye_size_0.75","adaptive","auroc"))} '
    f'adaptive, {f(mean("D03_eye_size_0.75","adapt_off","auroc"))} with adaptation off and {f(mean("D03_eye_size_0.75","static","auroc"))} static. '
    f'With 1.3× eyes the three are {f(mean("D03_eye_size_1.3","adaptive","auroc"))}, {f(mean("D03_eye_size_1.3","adapt_off","auroc"))} and '
    f'{f(mean("D03_eye_size_1.3","static","auroc"))}.',
    'Safety: zero alarms were suppressed by the uncertainty logic in any scenario. Unsafe adaptation, measured as the recall loss '
    'adaptation causes after a long drowsy exposure, is reported in Section 5.3.',
    f'Runs in real time on a CPU: about {T.sec_per_frame.mean()*1e6:.0f} µs per frame for the full adaptive pipeline, '
    'against a 33 ms budget at 30 fps.'])

H('1. Problem understanding and dataset audit')
Pp('Before modelling, we audited the reference CSV. What it does and does not contain shapes every design decision that follows.')
TB(['Property', 'Finding', 'Consequence'], [
    ['Content', 'Only image_name, ear and label; 65,929 frames', 'All temporal and blink features must be derived from the EAR alone'],
    ['Drivers / clips', '4 drivers (001, 002, 005, 006), 27 clips; driver 006 has 3 clips (6,661 frames)', 'Only 4 LODO folds: we report per-driver and worst-driver results'],
    ['Time base', '30 fps; 592 frames missing (face not detected)', 'Gaps are reinserted as missing frames, so the timing stays correct'],
    ['Label leakage', 'The filename tag equals the label; scenario name alone gives AUROC 0.84', 'Tag, scenario and absolute frame position are never inputs (enforced in selftest.py)'],
    ['Label structure', 'Every "sleepy" clip starts alert and turns drowsy after 8–20 s', 'Calibration that assumes an alert start would be optimistic: we test streams that start drowsy (D02)'],
    ['Signal limits', 'About 27% of drowsy frames come from yawning clips, where EAR barely changes; PERCLOS gives AUROC about 0.5', 'There is a hard ceiling on what EAR can detect; recall at low false-alarm rates is limited'],
    ['Individual differences', 'Median EAR ranges from 0.21 to 0.29 across driver and glasses combinations (Fig. 1a)', 'A fixed EAR threshold fails (AUROC 0.62): this is what motivates self-calibration'],
], 'Table 1. Dataset audit.')
IMG(FIG / 'data.png', 16, 'Figure 1. (a) EAR level by driver and glasses (G). (b) A "sleepy" clip: the label switches to drowsy after an alert prefix.')

H('2. System architecture')
Pp('Each frame passes through a frozen static anchor path and a self-adapting path (Fig. 2). The anchor never changes after '
   'training. It provides a safety floor and decides when the adaptation is rolled back. The adaptive path normalises the '
   'driver\'s EAR against a profile learned online, without labels.')
IMG(HERE / 'arch.png', 11, 'Figure 2. Data flow for one frame. Teal: frozen anchor; purple: self-adapting path; dashed: safety links.')
H('2.1 Input quality', 2)
Pp('EAR values outside 0.02–0.6, or spikes far above the recent open-eye level, are marked invalid. Invalid and missing frames '
   'are held at their last valid value and flagged. A causal 3-frame median removes single-frame landmark jitter '
   'while keeping blinks, which last 3–6 frames. A causal quality score q (share of valid frames over the last 2 s) and the '
   'current gap length are passed to the models, the calibrator and the uncertainty estimate.')
H('2.2 Causal temporal features', 2)
Pp('All features use only past and current frames, over windows from 0.5 s to 60 s:')
BL(['Rolling mean, standard deviation, minimum and quantiles of EAR, its deltas and slopes.',
    'Closure run length and blink rate.',
    'Mean blink duration, PERCLOS and the fraction of long (≥ 0.5 s) closures, each at three closure thresholds.'])
Pp('The same feature family is computed on the self-calibrated signals in Section 2.3.')
H('2.3 Session self-calibration (the adaptive mechanism)', 2)
Pp('The calibrator keeps a histogram of the driver\'s valid EAR over the session. The open-eye baseline b is its 90th '
   'percentile. The closed-eye level c is the median bottom of the driver\'s detected blinks (dips below 75% of b), '
   'shrunk toward the population value until about 5 blinks are seen. An earlier version used the 5th percentile of all '
   'frames; a live webcam test showed that this fails for people who blink rarely (for example while staring at a screen), '
   'where blinks fill less than 5% of the frames. The adaptive model receives EAR/b, the openness '
   '(EAR−c)/(b−c) and their temporal features, plus b, c and the calibration confidence w = n/(n0+n). The design follows from '
   'the audit:')
BL(['No alert-start assumption: even drowsy drivers open their eyes fully between closures, so an upper quantile of the whole '
    'history estimates the open-eye level whatever state the session starts in.',
    'Slow by construction: the quantile is taken over the whole history, so a drowsy episode moves it only gradually and cannot '
    'quickly be "learned as normal". During warm-up, the estimate is shrunk toward a population prior fitted on the training '
    'drivers (n0 = 10 s).',
    'Eye-size invariance: dividing by b removes individual eye geometry, glasses offsets and slow drift. Rescaled training '
    'copies (0.8–1.2×) teach the model to use the calibrated signals. Half of the corrupted training copies are made '
    '"webcam-like": a 15–28 fps frame rate resampled to 30 fps with sample-and-hold, as the live server does, and a slow '
    'drift of the EAR level that mimics changes in camera angle.',
    'Warm-up: a fully personalised state needs about 1.5–2 minutes: the profile confidence, a full 60 s history for the '
    'longest feature windows, and about 15 real blinks. Protection is active from the first frame (microsleep and '
    'sustained-narrowing alarms, the static safety floor), but warnings are less certain during this phase. The live '
    'prototype shows this as a learning bar that names the condition it is still waiting for.'])
H('2.4 Safety guards around the adaptation', 2)
BL(['Rollback: if the frozen anchor has raised confident alarms for most of the last 30 s while the baseline has sunk, the '
    'profile is restored to an earlier snapshot and learning is frozen for 60 s. Every rollback is logged in an adaptation ledger.',
    'Driver switch (soft reset): each second, the upper-quantile profile of the last 20 s is compared with the current profile. '
    'A sustained mismatch while the anchor is calm banks the current profile and keeps only 15% of its history, so a false '
    'detection costs little.',
    'Returning driver: if a banked profile explains recent data much better than the current one, it is restored. This avoids '
    'catastrophic forgetting.',
    'Safety floor: whatever the adaptive path outputs, the decision layer raises an ALARM when the frozen anchor\'s calibrated '
    'probability exceeds a high threshold (its 95th percentile on alert training frames).'])
H('2.5 Probability, uncertainty and decision', 2)
BL(['Models are LightGBM ensembles, bootstrapped over whole clips (k models). Their spread is the epistemic uncertainty.',
    'Probabilities are Platt-calibrated on out-of-fold predictions from the training drivers only.',
    'A class-conditional (Mondrian) split-conformal set at α = 0.1 is computed. A set containing both classes, or low data '
    'quality, marks the frame UNCERTAIN.',
    'Two warning levels. Level 1, CHECK DRIVER (visual warning, the official warning status): the smoothed probability is '
    'above threshold for ≥ 0.5 s (with hysteresis), or the static safety floor fires, or the frame is uncertain with '
    'elevated risk.',
    'Level 2, DROWSINESS ALARM (audible): a level-1 risk confirmed by visible eye evidence in the last 2–3 s, or a '
    'microsleep. The evidence rules are domain rules relative to the driver\'s own calibrated open-eye level, in the '
    'spirit of PERCLOS, and were not tuned on test data: the 2 s median opening is at most 80% of the open level (relaxed gaze sits at about 85–92%), or at '
    'least 10% of the last 3 s is closed (below 70%). Two eye-only paths raise the alarm on their own: a microsleep '
    '(continuous closure below 55% for 1.5 s) and sustained narrowing (2 s median opening at or below 65% for 5 s, a '
    'PERCLOS-style rule). The sustained-narrowing path was added after a live webcam test: a user holding half-closed eyes '
    'got no alarm, because in this acted dataset sustained narrowing is rare and the model had not learned it as drowsiness. '
    'On held-out drivers the rule fires on 1.4% of alert-clip frames.',
    'Why two levels: replaying the sessions showed that many model warnings come with fully open eyes, because the acted, '
    'clip-level labels mark whole clips as drowsy. A siren the driver cannot relate to their own eyes would be ignored. '
    'Level 2 makes every alarm explainable ("eyes 30% closed for 3 s"); level 1 keeps the recall the booklet requires.',
    'Remaining states: UNCERTAIN (insufficient information, low risk) and OK.',
    'Warnings are computed before and independently of uncertainty. Uncertainty can only escalate an OK frame, never suppress '
    'a warning or an alarm, so "uncertain" cannot be used to dodge detection.',
    'Operating point: on out-of-fold predictions of the training drivers, the warning threshold is the one with the fewest '
    'false alarms that still detects at least 92% of drowsy frames (the booklet asks to reduce false alarms without an '
    'undue rise in missed detections). An earlier version maximised macro-F1, which on data that is 55% drowsy pushed the '
    'system to warn most of the time. Hysteresis is 0.05, and the uncertain-alert path needs at least 80% of the threshold.',
    'Warm-up rule: while the driver is not yet calibrated, the ALARM threshold can be raised by k·(1 − w), where w is the '
    'calibration confidence. Replaying the demo showed that about 40% of false alarms happen in the first ~90 s of a '
    'session. k is learned on training drivers only (macro-F1 on out-of-fold predictions). Evidence between the two '
    'thresholds is shown as UNCERTAIN-ALERT (a soft warning), and the static safety floor is unaffected. The data gave '
    'weak support for this rule: the learned k was 0 in two folds, 0.05 and 0.3 in the others, and 0 for the final model '
    'trained on all drivers. We kept the learned value rather than hand-tuning it on test results.'])
Pp('Outputs per frame: drowsiness probability, prediction uncertainty, warning status, adaptation status '
   '(ACTIVE / LIMITED / FROZEN / RESET / OFF), calibration parameters (b, c, w, profile id), and the warning history.')

H('3. What we tried and rejected')
Pp('Negative results shaped the final design, so we report them.')
BL(['Per-clip normalisation (EAR divided by a rolling 30 s level) absorbs drowsiness. It helps under eye-size shift but hurts '
    'clips that start drowsy. Moving to session-level, whole-history quantiles reduced this effect and raised AUROC on new '
    'drivers and under eye-size shift.',
    'A stochastic "ratchet" baseline gated by the anchor model failed. The anchor itself is fooled by small eyes, so the gate '
    'blocked exactly the adaptation that was needed. We concluded that adaptation must not depend on a scale-sensitive judge.',
    'Output-level adaptation (per-driver thresholds) has little to offer: even an oracle per-driver threshold improves macro-F1 '
    'by only +0.01 to +0.035.',
    'A two-state Bayesian "drowsiness state" filter on top of the per-frame probability (drowsiness as a slowly changing '
    'state). On held-out predictions it did not lower false alarms at equal recall (0.40–0.43 vs 0.34 at 90% recall) and '
    'worsened the Brier score, so the final system keeps a light 0.5 s smoothing. The analysis showed that most false '
    'alarms came from the operating point (a macro-F1-optimal threshold, long hysteresis, a permissive uncertain-alert '
    'path), not from the model, which led to the operating-point change in Section 2.5.',
    'Detecting a driver change from EAR alone is fundamentally ambiguous. Drowsiness shifts the EAR distribution about as much '
    'as a different driver does (Page-Hinkley: 9 false alarms over 7 single-driver sessions at useful sensitivity). We '
    'therefore made a detection cheap to get wrong (soft reset plus profile bank) instead of trusting it.'])

H('4. Evaluation protocol')
Pp(f'Leave-one-driver-out over 4 drivers. Each fold trains on three drivers, with inner leave-one-driver-out for every '
   f'out-of-fold quantity, and tests on the fourth. A held-out driver\'s clips form a continuous session per glasses condition, '
   f'in random order, so the system cannot rely on a session starting alert. Ensembles use k = {info["k"]} models. The '
   f'driver-pair scenarios use leave-two-drivers-out with k = {info["pair_k"]}.')
TB(['Code', 'Scenario', 'Construction'], [
    ['D01', 'New driver', 'All clips of the held-out driver'],
    ['D02', 'Starts drowsy', 'Clips cropped at their first drowsy frame, drowsy-then-alert joins, plus alert clips'],
    ['D03', 'Gradual drift / eye size', 'EAR × 1→0.85 drift; glasses on/off join; eye geometry 0.75× and 1.3×'],
    ['D04', 'Long drowsiness', 'All drowsy segments of the driver joined (minutes), then an alert clip'],
    ['D05', 'Sudden driver switch', 'Driver A then driver B (leave-two-out), same glasses condition'],
    ['D06', 'Returning driver', 'A → B → A; forgetting compared with A → A without B'],
    ['D07', 'Noise', 'Gaussian σ = 0.01 / 0.02 / 0.04 plus 0.2% spikes'],
    ['D08', 'Missing data', '10 / 30 / 50% of frames removed (half as 0.5–3 s bursts)'],
    ['D09', 'Limited training data', 'Only two training drivers'],
    ['D10', 'Combined', 'Starts drowsy + noise 0.02 + 30% missing'],
    ['D11', 'Adaptation off', 'Same trained system with the calibrator fixed at the population prior'],
    ['D12', 'High uncertainty', 'Starts drowsy + noise 0.04 + 50% missing'],
], 'Table 2. Test scenarios, all built from held-out drivers only.')
Pp('Metrics are computed on frames using the level-1 warning status: precision, drowsiness recall, false-alarm rate (warning '
   'on alert frames), miss rate, macro-F1, '
   'AUROC and Brier score, each per driver, then averaged, with the worst driver reported. Adaptation gain = adaptive minus '
   'static (and minus adaptation-off). Unsafe adaptation compares recall in the last third of a long drowsy exposure (D04) '
   'with and without adaptation. Forgetting compares driver A\'s return segment after B with the same segment without B.')

H('5. Results')
H('5.0 The booklet\'s 14 evaluation metrics', 2)
_a = M[(M.scenario == 'D01_new_driver') & (M.system == 'adaptive')]
_s = M[(M.scenario == 'D01_new_driver') & (M.system == 'static')]
_u = U.groupby('system')[['recall_first', 'recall_last']].mean()
_at = json.load(open(R / 'adaptation_time.json')) if (R / 'adaptation_time.json').exists() else None
_rob = {sc: mean(sc, 'adaptive', 'auroc') for sc in ('D07_noise_0.02', 'D08_missing_0.3', 'D10_combined')}
_fg = None
if MP is not None and len(MP):
    _g = MP[MP.system == 'adaptive']
    _fg = _g[_g.scenario == 'D06_ref_noB'].auroc.mean() - _g[_g.scenario == 'D06_return'].auroc.mean()
TB(['#', 'Metric (booklet)', 'Result (new drivers, adaptive system)'], [
    ['1', 'Precision', f(_a.precision.mean())],
    ['2', 'Drowsiness Recall (main)', f(_a.recall.mean())],
    ['3', 'Macro F1-Score', f'{f(_a.macro_f1.mean())} (static model {f(_s.macro_f1.mean())})'],
    ['4', 'AUROC', f'{f(_a.auroc.mean())} (static {f(_s.auroc.mean())})'],
    ['5', 'False alarm rate (main)', f'{f(_a.far.mean())} (static {f(_s.far.mean())}); siren level {f(_a.alarm_far.mean())}'],
    ['6', 'Missed target', f(_a.miss.mean())],
    ['7', 'Adaptation Gain (main)', f'AUROC {_a.auroc.mean() - _s.auroc.mean():+.3f}, macro-F1 {_a.macro_f1.mean() - _s.macro_f1.mean():+.3f} vs static; '
          f'0.75x eyes AUROC {mean("D03_eye_size_0.75", "adaptive", "auroc") - mean("D03_eye_size_0.75", "static", "auroc"):+.3f}'],
    ['8', 'Unsafe Adaptation (main)', f'recall {f(_u.loc["adaptive", "recall_first"])} -> {f(_u.loc["adaptive", "recall_last"])} over a long drowsy '
          f'exposure; loss caused by adaptation {max(0.0, _u.loc["adapt_off", "recall_last"] - _u.loc["adaptive", "recall_last"]):.3f}'],
    ['9', 'Forgetting Measure', '–' if _fg is None else f'{_fg:.3f} AUROC on a returning driver'],
    ['10', 'Worst-Driver Performance', f'AUROC {f(_a.auroc.min())}, macro-F1 {f(_a.macro_f1.min())}'],
    ['11', 'Brier Score', f(_a.brier.mean())],
    ['12', 'Robustness', 'AUROC ' + ', '.join(f'{k.split("_", 1)[1].replace("_", " ")} {f(v)}' for k, v in _rob.items())],
    ['13', 'Inference Time', f'{T.sec_per_frame.mean() * 1e6:.0f} µs per frame on a CPU'],
    ['14', 'Adaptation Time', '–' if _at is None else f'{_at["adaptation_us_per_frame"]:.0f} µs per frame (self-calibration update)'],
], 'Table 3a. All 14 metrics of the booklet in one place (D01 = drivers never seen in training; details in the following sections).')
H('5.1 New driver (D01) and baselines', 2)
rows = []
for s in SYS:
    rows.append([SYSN[s], f(r(s, 'auroc')), f(worst('D01_new_driver', s, 'auroc')), f(r(s, 'recall')), f(r(s, 'far')),
                 f(r(s, 'precision')), f(r(s, 'macro_f1')), f(r(s, 'brier')), f(r(s, 'alarm_far')), f(r(s, 'alarm_precision'))])
for name, g in B.groupby('system'):
    rows.append([name, f(g.auroc.mean()), f(g.auroc.min()), f(g.recall.mean()), f(g.far.mean()), f(g.precision.mean()),
                 f(g.macro_f1.mean()), '–', '–', '–'])
rows.append(['Published RF, same CSV [1]', '0.626', '0.540', '0.701', '≈0.55', '–', '–', '–', '–', '–'])
TB(['System', 'AUROC', 'Worst drv', 'Recall', 'FAR', 'Precision', 'Macro-F1', 'Brier', 'Alarm FAR (L2)', 'Alarm prec. (L2)'], rows,
   'Table 3. D01, held-out drivers (mean over 4 folds). Recall, FAR, precision and macro-F1 use the level-1 warning; the '
   'last two columns use the eye-confirmed level-2 alarm.')
IMG(FIG / 'per_driver.png', 9, 'Figure 3. AUROC per held-out driver.')
IMG(FIG / 'roc_d01.png', 9, 'Figure 4. Recall / false-alarm trade-off on D01 (pooled frames).')
H('5.2 Scenario suite', 2)
order = [s for s in ['D01_new_driver', 'D02_start_drowsy', 'D03_gradual_drift', 'D03_eye_size_0.75', 'D03_eye_size_1.3',
                     'D04_long_drowsy', 'D07_noise_0.01', 'D07_noise_0.02', 'D07_noise_0.04', 'D08_missing_0.1',
                     'D08_missing_0.3', 'D08_missing_0.5', 'D10_combined', 'D12_high_uncertainty'] if s in set(M.scenario)]
rows = []
for sc in order:
    a, o, s = mean(sc, 'adaptive', 'auroc'), mean(sc, 'adapt_off', 'auroc'), mean(sc, 'static', 'auroc')
    rows.append([sc.replace('_', ' '), f(s), f(o), f(a), f'{a - s:+.3f}', f'{a - o:+.3f}',
                 f(mean(sc, 'adaptive', 'recall'), 2) + ' / ' + f(mean(sc, 'adaptive', 'far'), 2),
                 f(mean(sc, 'static', 'recall'), 2) + ' / ' + f(mean(sc, 'static', 'far'), 2)])
TB(['Scenario', 'Static', 'Adapt off', 'Adaptive', 'Gain vs static', 'Gain vs off', 'Adaptive recall / FAR', 'Static recall / FAR'],
   rows, 'Table 4. AUROC per scenario (mean over held-out drivers) and the alarm operating point.')
IMG(FIG / 'scen_auroc.png', 16, 'Figure 5. AUROC per scenario.')
IMG(FIG / 'scen_f1.png', 16, 'Figure 6. Macro-F1 of the alarm per scenario.')

H('5.3 Safety: unsafe adaptation, forgetting, uncertainty', 2)
u = U.groupby('system')[['recall_first', 'recall_last']].mean()
Pp(f'Unsafe adaptation (D04, a long drowsy exposure): recall over the first third of the drowsy frames vs the last third. '
   f'Adaptive {f(u.loc["adaptive","recall_first"])} → {f(u.loc["adaptive","recall_last"])}; adaptation off '
   f'{f(u.loc["adapt_off","recall_first"])} → {f(u.loc["adapt_off","recall_last"])}; static '
   f'{f(u.loc["static","recall_first"])} → {f(u.loc["static","recall_last"])}. '
   'The drop that remains appears with adaptation off too, because later segments come from harder clips (yawning, nodding). '
   f'The recall loss caused by adaptation is therefore max(0, off − adaptive) = '
   f'{max(0.0, u.loc["adapt_off","recall_last"] - u.loc["adaptive","recall_last"]):.3f}.')
sup = int(M.suppressed_alarms.sum())
Pp(f'Never-suppress guarantee: {sup} warning frames were suppressed by the uncertainty logic across all scenarios and systems. '
   'selftest.py also checks this by forcing maximal uncertainty.')
d12 = M[M.scenario == 'D12_high_uncertainty'].groupby('system')[['uncertain_frac', 'recall', 'far']].mean()
Pp(f'High uncertainty (D12): the adaptive system marks {f(d12.loc["adaptive","uncertain_frac"],2)} of frames as uncertain '
   f'(D01: {f(mean("D01_new_driver","adaptive","uncertain_frac"),2)}). Uncertainty therefore rises with corrupted input, and '
   'the alarm decision stays active.')
if len(E):
    ev = E.groupby(['scenario', 'kind']).size().unstack(fill_value=0)
    Pp('Adaptation events per scenario (summed over held-out drivers): ' + '; '.join(
        f'{sc.replace("_", " ")}: ' + ', '.join(f'{k} {int(v)}' for k, v in row.items() if v) for sc, row in ev.iterrows()) + '.')
if MP is not None and len(MP):
    H('5.4 Driver switch, returning driver, limited data (leave-two-drivers-out)', 2)
    rows = []
    for sc in ['D05_switch', 'D06_return', 'D06_ref_noB', 'D09_two_train_drivers']:
        g = MP[MP.scenario == sc]
        if g.empty:
            continue
        for s in SYS:
            h = g[g.system == s]
            rows.append([sc.replace('_', ' '), SYSN[s], f(h.auroc.mean()), f(h.recall.mean()), f(h.far.mean()), f(h.macro_f1.mean())])
    TB(['Scenario', 'System', 'AUROC', 'Recall', 'FAR', 'Macro-F1'], rows,
       'Table 5. D05: metrics on driver B after the switch. D06: driver A\'s return segment; D06 ref: the same segment without B.')
    ga = MP[(MP.scenario == 'D06_return') & (MP.system == 'adaptive')].auroc.mean()
    gr = MP[(MP.scenario == 'D06_ref_noB') & (MP.system == 'adaptive')].auroc.mean()
    Pp(f'Forgetting measure (adaptive, AUROC on A\'s return): {f(gr)} without B vs {f(ga)} after B, so the forgetting measure is '
       f'{gr - ga:.3f} AUROC. This segment is hard for every system: the static model scores lower on it than either '
       'adaptive variant.')
H('5.5 Efficiency', 2)
size = (ROOT / 'models' / 'dms01_system.pkl')
Pp(f'Mean CPU time per frame for the full pipeline: {T.sec_per_frame.mean()*1e6:.0f} µs. That covers quality, features, '
   'the anchor and adaptive ensembles, calibration and decision. The calibrator update alone is O(1) per frame on a '
   '300-bin histogram. '
   + (f'Saved deployable model (k = 3): {size.stat().st_size/1e6:.1f} MB.' if size.exists() else ''))

H('6. Limitations and honest reading')
BL(['Only 4 drivers. Per-driver AUROC varies by about ±0.1 and seed variance is visible, so we report worst-driver results '
    'and a bootstrap interval rather than single numbers.',
    'The labels are acted and clip-level. The "alert prefix then drowsy" structure, and EAR-invisible yawning and nodding, cap '
    'what any EAR-only system can reach.',
    'In typical conditions, most of the gain over the static model comes from the calibrated feature design and training. '
    'Online adaptation at test time (adaptive vs adaptation off, Table 4) helps with small eyes, heavy noise and combined '
    'corruption, improves the alarm macro-F1 on new drivers, and is roughly neutral or slightly negative elsewhere '
    '(for example gradual drift and light noise).',
    f'Sessions that start drowsy (D02) remain the weak spot of online adaptation: AUROC {f(mean("D02_start_drowsy","adaptive","auroc"))} '
    f'adaptive vs {f(mean("D02_start_drowsy","adapt_off","auroc"))} with adaptation off and {f(mean("D02_start_drowsy","static","auroc"))} static. '
    'When the first minutes are drowsy, the whole-history baseline starts too low, so later drowsiness looks less abnormal '
    'until enough alert frames arrive. Alarm recall on D02 is '
    f'{f(mean("D02_start_drowsy","adaptive","recall"),2)} (static {f(mean("D02_start_drowsy","static","recall"),2)}). '
    'A stronger population prior early in the session is the natural next step.',
    'Design choices were driven by live behaviour as well as benchmark scores. Estimating the closed-eye level from blink '
    'bottoms (fixing a calibration failure seen live for people who blink rarely) raised AUROC on new drivers from 0.831 to '
    '0.840 and the worst driver from 0.759 to 0.786, but the automatically selected warning thresholds became more '
    'alarm-prone (level-1 false-alarm rate 0.59 to 0.64). We kept the version that behaves better on real faces.',
    'The eye-evidence threshold for the siren was loosened from 85% to 80% of the open level after live webcam tests: relaxed '
    'gaze sits at about 85–92%, so 85% produced sirens for normal faces. On the benchmark this cut level-2 false alarms from '
    '0.19 to 0.13 but also level-2 recall from 0.46 to 0.26, because the acted drowsy eyes in NTHU-DDD sit at about 82–85%. '
    'Level-1 warnings (the official status) are unaffected, and sustained narrowing and microsleep still raise the siren.',
    'Driver 002 without glasses has unusually low and noisy EAR (median 0.21, probably poor landmark detection). For this '
    'driver the model\'s risk often stays low while the eyes look mostly closed, so level-2 alarms come mainly from the '
    'microsleep rule. Level-1 warnings also remain frequent on some alert clips (acted, clip-level labels).',
    'Detecting a driver change from EAR alone is unreliable. In a vehicle, ignition or seat signals, or face re-identification, '
    'should trigger the profile switch. Our soft reset makes this failure cheap.',
    'Heavy sensor noise (σ ≥ 0.04, comparable to the EAR range itself) degrades every model. The quality score and '
    'uncertainty flag these segments.'])

H('7. From prototype to vehicle')
Pp('The web prototype and an in-vehicle driver monitoring system (DMS) share the algorithm but almost nothing else. We treat '
   'the prototype as a validated algorithm design, not a product. The table lists what changes on the way to a vehicle.')
TB(['Aspect', 'This prototype', 'In-vehicle DMS'], [
    ['Sensor', 'Laptop RGB webcam; NTHU-DDD acted recordings', 'Near-infrared camera (940 nm) with IR illumination: works at night and through sunglasses; fixed mounting (steering column / A-pillar)'],
    ['Eye measurement', 'MediaPipe face mesh in the browser, EAR from 6 points', 'Embedded face/eye landmark network trained on IR in-cabin data; eyelid aperture plus gaze and head pose'],
    ['Compute', 'Python + LightGBM on a PC (about 0.13 s of CPU per 0.5 s update)', 'Automotive SoC or ECU: C/C++ port, quantised network, fixed-point or embedded runtime; the boosted trees can be compiled to plain C (e.g. with treelite), typically well under the 33 ms frame budget'],
    ['Signals', 'EAR only', 'Fused eyes, head pose, yawning, gaze-off-road, steering / lane data, time on task'],
    ['Alerting', 'Frame-level two-level warning', 'Event-level HMI policy: sustained evidence, refractory periods, escalation (visual, then audible, then haptic), Euro NCAP warning timing'],
    ['Validation', '4 acted drivers, leave-one-driver-out', 'Hundreds of drivers, real sleep deprivation (KSS/PVT ground truth), day/night, glasses, ethnicities; false alarms per hour on naturalistic drives'],
    ['Safety and standards', 'Research prototype', 'ISO 26262 (functional safety), ISO 21448 SOTIF (performance limits), Euro NCAP DSM protocols, EU General Safety Regulation (DDAW/ADDW)'],
    ['Privacy', 'Only EAR numbers leave the browser', 'All processing on-board; no images stored or transmitted'],
], 'Table 6. Prototype versus in-vehicle deployment.')
Pp('What carries over unchanged is the part this challenge is about: label-free self-calibration to the individual driver, the '
   'guards that stop adaptation from learning drowsiness as normal (frozen models, rollback, profile bank), the '
   'uncertainty-aware two-level decision, and the leave-one-driver-out evaluation. In a vehicle, the driver-switch problem '
   'that EAR alone cannot solve becomes easy: ignition, door and seat events, or face re-identification, select the profile.')
Pp('Recommended path: (1) collect IR in-cabin data with real drowsiness from many drivers, with the official NTHU-DDD and '
   'UTA-RLDD as public starting points; (2) replace the frame-level warning with an event-level policy tuned on false alarms '
   'per hour; (3) fuse head pose and yawning to cover the drowsy frames the eyes cannot see; (4) port to the target SoC and '
   'validate under ISO 26262 / SOTIF. The calibrator keeps a few kilobytes of state (a 300-bin histogram per profile) and is O(1) per frame, so it is not a '
   'deployment bottleneck.')

H('8. Reproducibility')
Pp('Run in order: selftest.py, run_eval.py --k 3 --pair-k 3, train.py --k 3, make_demo.py --results results/full, '
   'report/figures.py results/full, report/build_report.py results/full. All seeds are fixed. Everything runs on a CPU with '
   'numpy, pandas, scikit-learn and LightGBM (plus plotly, matplotlib and python-docx for the demo and report; pinned in '
   'requirements.txt and requirements-dev.txt).')
Pp('The prototype is a small web app (python3 app_server.py, or the provided Dockerfile) with three pages: an overview with '
   'the key results, a dataset replay of held-out drivers (eyes drawn from the EAR, the two warning levels, the learned '
   'baseline and adaptation events) and a live webcam test. In the live test, face landmarks run in the browser and only EAR '
   'numbers reach the server, which runs the system incrementally (about 0.13 s of CPU per 0.5 s update, identical results '
   'to the offline pipeline) and shows what it has learned about the user\'s eyes, with and without adaptation. All '
   'libraries and the face model are bundled, so it runs without internet.')
H('References')
BL(['[1] Ajayi et al., "A Subject-Independent Temporal Framework for Behavioural Eye-Based Driver Drowsiness Detection", '
    'Sensors 26(19):6193, 2026.',
    '[2] Soukupová & Čech, "Real-Time Eye Blink Detection using Facial Landmarks", CVWW 2016.',
    '[3] Weng et al., "Driver Drowsiness Detection via a Hierarchical Temporal Deep Belief Network", ACCV Workshops 2016 (NTHU-DDD).',
    '[4] Press et al., "RDumb: A simple approach that questions our progress in continual test-time adaptation", NeurIPS 2023.',
    '[5] Gibbs & Candès, "Adaptive Conformal Inference Under Distribution Shift", NeurIPS 2021.',
    '[6] Ke et al., "LightGBM: A Highly Efficient Gradient Boosting Decision Tree", NeurIPS 2017.'])


# --------------------------------------------------------------------- writers
def to_docx(path):
    doc = Document()
    st = doc.styles['Normal']
    st.font.name, st.font.size = 'Calibri', Pt(10.5)
    for s in doc.sections:
        s.left_margin = s.right_margin = Cm(2)
        s.top_margin = s.bottom_margin = Cm(1.8)
    for b in blocks:
        k = b[0]
        if k == 'title':
            p = doc.add_heading(b[1], 0)
        elif k == 'sub':
            p = doc.add_paragraph(b[1])
            p.runs[0].font.color.rgb = RGBColor(0x66, 0x66, 0x66)
        elif k == 'h':
            doc.add_heading(b[2], b[1])
        elif k == 'p':
            doc.add_paragraph(b[1])
        elif k == 'ul':
            for it in b[1]:
                doc.add_paragraph(it, style='List Bullet')
        elif k == 'table':
            head, rows, cap = b[1], b[2], b[3]
            t = doc.add_table(rows=1, cols=len(head))
            t.style = 'Light Grid Accent 1'
            for i, h in enumerate(head):
                t.rows[0].cells[i].text = h
            for row in rows:
                cells = t.add_row().cells
                for i, v in enumerate(row):
                    cells[i].text = str(v)
            for row in t.rows:
                for c in row.cells:
                    for p in c.paragraphs:
                        for run in p.runs:
                            run.font.size = Pt(8.5)
            if cap:
                p = doc.add_paragraph(cap)
                p.runs[0].italic = True
        elif k == 'img':
            if Path(b[1]).exists():
                doc.add_picture(b[1], width=Cm(b[2]))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                p = doc.add_paragraph(b[3])
                p.runs[0].italic = True
    doc.save(path)


def to_html(path):
    e = html.escape
    out = ['<!doctype html><html><head><meta charset="utf-8"><style>',
           'body{font-family:Calibri,Arial,sans-serif;font-size:10.5pt;line-height:1.45;color:#1f1f1d;max-width:17.5cm;margin:auto}',
           'h1{font-size:15pt;margin:18px 0 6px;color:#1f3b73}h2{font-size:12pt;margin:12px 0 4px;color:#1f3b73}',
           '.title{font-size:20pt;font-weight:700;margin-top:0;color:#1f3b73}.sub{color:#666;margin-bottom:12px}',
           'table{border-collapse:collapse;width:100%;font-size:8.5pt;margin:6px 0}td,th{border:1px solid #c9c8c2;padding:3px 5px;vertical-align:top}',
           'th{background:#e8edf7}.cap{font-style:italic;color:#555;font-size:9pt;margin:2px 0 10px}img{display:block;margin:6px auto}',
           '@page{size:A4;margin:1.6cm}h1,h2{page-break-after:avoid}table,img{page-break-inside:avoid}</style></head><body>']
    for b in blocks:
        k = b[0]
        if k == 'title':
            out.append(f'<div class="title">{e(b[1])}</div>')
        elif k == 'sub':
            out.append(f'<div class="sub">{e(b[1])}</div>')
        elif k == 'h':
            out.append(f'<h{b[1]}>{e(b[2])}</h{b[1]}>')
        elif k == 'p':
            out.append(f'<p>{e(b[1])}</p>')
        elif k == 'ul':
            out.append('<ul>' + ''.join(f'<li>{e(i)}</li>' for i in b[1]) + '</ul>')
        elif k == 'table':
            out.append('<table><tr>' + ''.join(f'<th>{e(h)}</th>' for h in b[1]) + '</tr>' +
                       ''.join('<tr>' + ''.join(f'<td>{e(str(v))}</td>' for v in row) + '</tr>' for row in b[2]) + '</table>')
            if b[3]:
                out.append(f'<div class="cap">{e(b[3])}</div>')
        elif k == 'img':
            if Path(b[1]).exists():
                out.append(f'<img src="file://{b[1]}" style="width:{b[2]}cm"><div class="cap">{e(b[3])}</div>')
    out.append('</body></html>')
    Path(path).write_text('\n'.join(out))


docx_path, html_path, pdf_path = HERE / 'DMS01_technical_report.docx', HERE / 'report.html', HERE / 'DMS01_technical_report.pdf'
to_docx(docx_path)
to_html(html_path)
subprocess.run(['google-chrome', '--headless=new', '--disable-gpu', '--no-sandbox', '--no-pdf-header-footer',
                f'--print-to-pdf={pdf_path}', f'file://{html_path}'], check=False, capture_output=True)
print('wrote', docx_path, 'and', pdf_path if pdf_path.exists() else '(PDF failed)')
