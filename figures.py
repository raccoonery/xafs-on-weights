#!/usr/bin/env python3
"""Draw the pictures from results/. Needs matplotlib."""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
T = [m for m in json.loads((HERE / 'results/integers.json').read_text()) if 'chi' in m]
D = json.loads((HERE / 'results/disorder.json').read_text())
T.sort(key=lambda m: m['chi'][99])
COL = plt.cm.viridis(np.linspace(.05, .85, len(T)))
name = lambda r: r.split('/')[1].replace('-Instruct', '')
plt.rcParams.update({'font.size': 13, 'axes.spines.top': False, 'axes.spines.right': False})

# 1. shells
fig, ax = plt.subplots(1, 2, figsize=(18, 9), width_ratios=(1, 1.35))
for a, lo, hi, step, gap in ((ax[0], 1, 55, 10, .2), (ax[1], 1, 450, 100, .24)):
    for x in range(step, hi + 1, step): a.axvline(x, color='#c33', lw=1, alpha=.35, zorder=0)
    for i, (m, c) in enumerate(zip(T, COL)):
        y = np.array(m['chi'])[lo - 1:hi]; R = np.arange(lo, hi + 1)
        a.plot(R, y - y[-10:].mean() + i * gap, color=c, lw=1.8 if hi < 100 else 1.1)
        if hi > 100: a.text(hi + 5, i * gap, name(m['model']), color=c, va='center', fontsize=13)
    a.set_yticks([]); a.spines['left'].set_visible(False); a.set_xlim(lo, hi)
    a.set_xticks(range(step, hi + 1, step))
ax[0].set_xlabel('how far apart the two numbers are'); ax[1].set_xlabel('how far apart the two numbers are')
ax[0].set_title('a bump every 10', loc='left'); ax[1].set_title('and a taller one every 100', loc='left')
fig.suptitle('How alike a model stores n and n+R, averaged over the numbers 0 to 999 (each curve shifted up for room)', x=.01, ha='left', fontsize=17)
fig.tight_layout(); fig.savefig(HERE / 'shells.png', dpi=110); plt.close(fig)

# 2. number line or spelling
fig, a = plt.subplots(figsize=(13, 5.6))
for i, (m, c) in enumerate(zip(T, COL)):
    k = m['carry']
    a.plot([k['tens_far'], k['tens_near']], [i, i], color=c, lw=3, alpha=.5)
    a.scatter(k['tens_near'], i, s=150, color=c, zorder=3); a.scatter(k['tens_far'], i, s=150, facecolor='white', edgecolor=c, lw=2.5, zorder=3)
    a.text(k['tens_near'] + .012, i, f"{k['tens_wins']} of 81", va='center', fontsize=12, color='#555')
top = T[-1]['carry']; y = len(T) - 1
a.text(top['tens_far'], y + .38, '359 and 340', ha='center'); a.text(top['tens_near'], y + .38, '349 and 350', ha='center')
a.set_yticks(range(len(T)), [name(m['model']) for m in T]); a.set_ylim(-.6, len(T) - .1); a.set_xlim(0, .64)
a.set_xlabel('how alike (mean cosine over 81 matched pairs)')
a.set_title('Same digits in the same places. The pair that is one apart is always closer.', loc='left', fontsize=16)
fig.tight_layout(); fig.savefig(HERE / 'carry.png', dpi=110); plt.close(fig)

# 3. heat or dilution
P = D['periods']; C2 = plt.cm.plasma(np.linspace(.0, .8, len(P)))
fig, ax = plt.subplots(1, 2, figsize=(16, 5.8), sharey=True)
for j, (p, c) in enumerate(zip(P, C2)):
    for a, kind in zip(ax, ('noise', 'heat')):
        xs = [float(x) for x in next(iter(D['models'].values()))[kind]]
        Y = np.array([[v[j] for v in m[kind].values()] for m in D['models'].values()])
        a.plot([0] + xs, np.r_[1, Y.mean(0)], 'o' if kind == 'heat' else 'o-', color=c, ms=8, label=f'every {p:g}')
        if kind == 'heat':
            s = np.linspace(0, 2, 200); d = np.arange(-15, 16)
            from math import erf
            phi = [1 if q == 0 else abs(sum((erf((k + .5) / q / 2**.5) - erf((k - .5) / q / 2**.5)) / 2 * np.exp(2j * np.pi * k / p) for k in d)) ** 2 for q in s]
            a.plot(s, phi, color=c, lw=1.5)
ax[0].set_title('Dilution: add noise and every period fades together', loc='left'); ax[0].set_xlabel('noise, relative to the embedding')
ax[1].set_title('Heat: shake the numbers about and short periods die first', loc='left'); ax[1].set_xlabel('typical shake, in whole numbers (lines: predicted, nothing fitted)')
ax[0].set_ylabel('strength left'); ax[0].axhline(0, color='#999', lw=.8); ax[1].axhline(0, color='#999', lw=.8); ax[0].legend(frameon=False)
fig.tight_layout(); fig.savefig(HERE / 'heat.png', dpi=110)
dev = max(abs(a - b) for m in D['models'].values() for k in m['heat'] for a, b in zip(m['heat'][k], m['heat_predicted'][k]))
spread = max(max(v) - min(v) for m in D['models'].values() for v in m['noise'].values())
print('worst heat miss', round(dev, 3), '· widest spread between periods under noise', round(spread, 3))
