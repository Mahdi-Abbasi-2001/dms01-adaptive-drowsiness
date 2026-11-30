"""Report figures from the data and results/ (python3 report/figures.py [results_dir])."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dms01.data import load_streams  # noqa: E402

R = Path(sys.argv[1] if len(sys.argv) > 1 else 'results/full')
OUT = Path(__file__).parent / 'fig'
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.dpi': 150, 'savefig.bbox': 'tight'})
C = {'static': '#9a9890', 'adapt_off': '#d08a1e', 'adaptive': '#3a63b8'}
NAMES = {'static': 'Static anchor (non-adaptive)', 'adapt_off': 'Same system, adaptation off (D11)',
         'adaptive': 'Adaptive system'}

# ---------------------------------------------------------------- data figure
S = load_streams()
fig, ax = plt.subplots(1, 2, figsize=(9.5, 3), gridspec_kw={'width_ratios': [1, 1.6], 'wspace': 0.25})
groups = [(d, g) for d in sorted(S.drv.unique()) for g in ('glasses', 'noglasses')]
vals = [S[(S.drv == d) & (S.gl == g)].ear.dropna().to_numpy() for d, g in groups]
ok = [i for i, v in enumerate(vals) if len(v)]
ax[0].boxplot([vals[i] for i in ok], showfliers=False, widths=0.6)
ax[0].set_xticks(range(1, len(ok) + 1), [f'{groups[i][0]}\n{"G" if groups[i][1] == "glasses" else "noG"}' for i in ok])
ax[0].set_ylabel('EAR')
ax[0].set_title('a) EAR by driver / glasses', loc='left')
s = S[S.sid == '005_glasses_sleepyCombination']
t = s.t / 30
ax[1].fill_between(t, 0, 0.45, where=s.label == 1, color='#c8352d', alpha=0.12, lw=0, label='labelled drowsy')
ax[1].plot(t, s.ear, lw=0.5, color='#555')
ax[1].set_ylim(0, 0.45)
ax[1].set_xlabel('time (s)')
ax[1].set_title('b) A "sleepy" clip: alert prefix, then drowsy', loc='left')
ax[1].legend(loc='lower right', frameon=False)
fig.savefig(OUT / 'data.png')
plt.close(fig)

# ---------------------------------------------------------------- results figures
M = pd.read_csv(R / 'metrics_lodo.csv')
order = ['D01_new_driver', 'D02_start_drowsy', 'D03_gradual_drift', 'D03_eye_size_0.75', 'D03_eye_size_1.3',
         'D04_long_drowsy',
         'D07_noise_0.01', 'D07_noise_0.02', 'D07_noise_0.04', 'D08_missing_0.1', 'D08_missing_0.3',
         'D08_missing_0.5', 'D10_combined', 'D12_high_uncertainty']
order = [o for o in order if o in set(M.scenario)]
for metric, fname, lab in (('auroc', 'scen_auroc.png', 'AUROC'), ('macro_f1', 'scen_f1.png', 'Macro-F1 (level-1 warning)')):
    g = M.groupby(['scenario', 'system'])[metric].mean().unstack()
    fig, ax = plt.subplots(figsize=(9, 3.2))
    x = np.arange(len(order))
    for i, sname in enumerate(('static', 'adapt_off', 'adaptive')):
        ax.bar(x + (i - 1) * 0.27, g.loc[order, sname], 0.27, color=C[sname], label=NAMES[sname])
    ax.set_xticks(x, [o.replace('_', ' ', 1).replace('_', ' ') for o in order], rotation=35, ha='right')
    ax.set_ylabel(lab)
    ax.set_ylim(0.2 if metric == 'macro_f1' else 0.4, None)
    ax.legend(frameon=False, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0), fontsize=8)
    fig.savefig(OUT / fname)
    plt.close(fig)

# per-driver D01
d1 = M[M.scenario == 'D01_new_driver'].pivot_table(index='drv', columns='system', values='auroc')
fig, ax = plt.subplots(figsize=(4.5, 2.8))
x = np.arange(len(d1))
for i, sname in enumerate(('static', 'adapt_off', 'adaptive')):
    ax.bar(x + (i - 1) * 0.27, d1[sname], 0.27, color=C[sname], label=NAMES[sname])
ax.set_xticks(x, [f'driver {int(d):03d}' for d in d1.index])
ax.set_ylim(0.4, 1.08)
ax.set_ylabel('AUROC (held-out driver)')
ax.legend(frameon=False, fontsize=7, loc='upper center', ncol=3, bbox_to_anchor=(0.5, 1.12))
fig.savefig(OUT / 'per_driver.png')
plt.close(fig)

# operating curves on D01 from saved predictions (recall vs false-alarm rate)
import pickle  # noqa: E402
P = pickle.load(open(R / 'preds_lodo.pkl', 'rb'))
d01 = pd.concat([o for (d, c), o in P.items() if c == 'D01_new_driver'])
d01 = d01[d01.label.notna()]
fig, ax = plt.subplots(figsize=(4.5, 3))
for col, name, color in (('p_static_sys', 'static', C['static']), ('p', 'adaptive', C['adaptive'])):
    y, p = d01.label.to_numpy(), d01[col].to_numpy()
    th = np.linspace(0, 1, 201)
    rec = [(p[y == 1] >= t).mean() for t in th]
    far = [(p[y == 0] >= t).mean() for t in th]
    ax.plot(far, rec, color=color, label=NAMES[name])
ax.set_xlabel('false-alarm rate (alert frames)')
ax.set_ylabel('drowsiness recall')
ax.legend(frameon=False, fontsize=7, loc='lower right')
ax.set_title('Recall / false-alarm trade-off (D01, pooled)', loc='left', fontsize=9)
fig.savefig(OUT / 'roc_d01.png')
plt.close(fig)
print('figures written to', OUT)
