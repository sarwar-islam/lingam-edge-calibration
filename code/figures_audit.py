"""Figures 5 to 9 of the revised paper, from results/audit/*.csv. Style shared with figures.py."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figures as F, pandas as pd, numpy as np; plt, C, N, SUB, save = F.plt, F.C, F.N, F.SUB, F.save
c = pd.read_csv('results/audit/structure_cells.csv'); B = c[c.design == 'BASE']; MT = {'A': 'A: other incomplete variables', 'B': 'B: the variable itself', 'C': 'C: an unrecorded variable', 'D': 'D: itself and another'}
def xt(a, t): a.set_xticks(t, [f'{v:g}' for v in t]); a.minorticks_off()
DASH = (0, (6, 4))
f, ax = plt.subplots(2, 4, figsize=(10, 5.2), sharey='row', sharex=True)
for j, m in enumerate(MT):
    for i, v in enumerate(('brier', 'gap')):
        a = ax[i, j]
        if i: a.axhline(0, color=SUB, lw=1.2, ls=DASH)
        for k in C: g = B[(B.mech == m) & (B.rate == .3) & (B.method == k)].sort_values('n'); a.plot(g.n, g[v], color=C[k], lw=2, marker='o', ms=5, mec='white', mew=1, label=N[k])
        if m == 'C': g = B[(B.mech == m) & (B.rate == .3) & (B.method == 'MI+U')].sort_values('n'); a.plot(g.n, g[v], color=C['MI'], lw=1.6, ls=':', marker='s', ms=4.5, mec='white', mew=1, label='Imputation with the unrecorded variable')
        a.set_xscale('log'); xt(a, [500, 1500, 5000])
    ax[0, j].set_title(MT[m]); ax[1, j].set_xlabel('Sample size n')
ax[0, 0].set_ylabel('Brier loss'); ax[0, 0].set_ylim(0); ax[1, 0].set_ylabel('Overconfidence gap'); h, l = ax[0, 2].get_legend_handles_labels(); f.legend(h, l, loc='upper center', ncol=5, bbox_to_anchor=(.5, 1.0), fontsize=8.5); f.tight_layout(rect=(0, 0, 1, .95)); save(f, 'fig6_structure')
f, ax = plt.subplots(1, 4, figsize=(10, 2.9), sharey=True)
for a, m in zip(ax, MT):
    for k in C:
        # rate 0.3 limited to graphs 0-99 so that every rate uses the same graphs
        S = SB = globals().setdefault('SB', pd.read_pickle('results/audit/std_perdataset.pkl').query("design == 'BASE' and n == 1500 and rep < 100")); g = S[(S.mech == m) & (S.method == k)].groupby('rate').brier.mean(); a.plot(g.index*100, g.values, color=C[k], lw=2, marker='o', ms=5, mec='white', mew=1, label=N[k])
    xt(a, [10, 30, 50, 70]); a.set_title(MT[m]); a.set_xlabel('Missing per variable (%)')
ax[0].set_ylabel('Brier loss (lower is better)'); ax[0].set_ylim(0); f.legend(*ax[0].get_legend_handles_labels(), loc='upper center', ncol=4, bbox_to_anchor=(.5, 1.1)); save(f, 'fig7_severity')
A = pd.read_csv('results/audit/ablation_cells.csv'); V = [('P.P', 'Package order, package edges (m-LiNGAM)'), ('U.P', 'Complete-row order, package edges'), ('W.P', 'Weighted order, package edges'), ('T.P', 'True order, package edges'), ('P.T', 'Package order, weighted-t edges'), ('U.T', 'Complete-row order, weighted-t edges'), ('W.T', 'Weighted order, weighted-t edges (ours)'), ('T.T', 'True order, weighted-t edges'), ('LD.T', 'Complete-row order, unweighted-t edges')]
f, ax = plt.subplots(1, 3, figsize=(10, 3.9), sharey=True)
for a, n in zip(ax, (500, 1500, 5000)):
    for i, (v, t) in enumerate(V): r = A[(A.n == n) & (A.variant == v)].iloc[0]; col = C['MLINGAM'] if v.endswith('.P') else C['LD'] if v == 'LD.T' else C['MI']; y = len(V)-i; a.plot([r.brier-1.96*r.brier_se, r.brier+1.96*r.brier_se], [y, y], color=col, lw=2); a.scatter(r.brier, y, s=40, color=col, edgecolor='white', lw=1, zorder=3)
    a.axvline(A[(A.n == n) & (A.variant == 'FULL.P')].brier.iloc[0], color=SUB, lw=1.2, ls=DASH, zorder=1); a.set_title(f'n = {n:,}'); a.set_xlabel('Brier loss'); a.set_xlim(0, .058)
ax[0].set_yticks([len(V)-i for i in range(len(V))], [t for _, t in V]); save(f, 'fig8_ablation')
G = pd.read_csv('results/audit/cal_groups.csv'); G = G[(G.a == 'raw') & (G.b == 'both-clipped')]; gs = sorted(G.group.unique())
f, ax = plt.subplots(1, 3, figsize=(10, 4.6), sharey=True, sharex=True)
for a, m in zip(ax, ('LD', 'MI', 'MLINGAM')):
    a.axvline(0, color=SUB, lw=1.2, ls=DASH, zorder=1)
    for i, g in enumerate(gs): r = G[(G.group == g) & (G.method == m)].iloc[0]; y = len(gs)-i; a.plot([r.lo, r.hi], [y, y], color=C[m], lw=2); a.scatter(r['diff'], y, s=38, color=C[m], edgecolor='white', lw=1, zorder=3)
    a.set_title(N[m]); a.set_xlabel('Log loss saved by recalibration')
ax[0].set_yticks([len(gs)-i for i in range(len(gs))], [g[3:] for g in gs]); save(f, 'fig9_calibration_shift'); print('audit figures written')
