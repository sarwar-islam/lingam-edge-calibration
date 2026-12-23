import glob, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
C = {'FULL': '#8a8a8a', 'LD': '#f47230', 'MI': '#00b894', 'MLINGAM': '#257de0'}; N = {'FULL': 'Full data (reference)', 'LD': 'Listwise deletion', 'MI': 'Bootstrap imputation', 'MLINGAM': 'm-LiNGAM'}
MT = {'MCAR': 'MCAR (completely random)', 'MAR': 'MAR (depends on observed)', 'MNAR': 'MNAR (depends on missing)', 'SELF': 'Self-masking MNAR'}; INK, SUB, GRID = '#191919', '#666666', '#e6e6e6'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 9, 'text.color': INK, 'axes.labelcolor': SUB, 'xtick.color': SUB, 'ytick.color': SUB, 'axes.edgecolor': GRID, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': .8, 'axes.axisbelow': True, 'savefig.dpi': 200, 'axes.titlesize': 9.5, 'axes.titlelocation': 'left', 'legend.frameon': False})
def save(f, n): f.savefig(f'figures/{n}.png', bbox_inches='tight', facecolor='white'); plt.close(f)
c = pd.read_csv('results/official/cells.csv')
# 1 Brier by n and mechanism, 30% missing
f, ax = plt.subplots(1, 4, figsize=(10, 2.9), sharey=True)
for a, m in zip(ax, MT):
    for k in C:
        g = c[(c.mech == m) & (c.method == k) & (c.rate == .3)]; a.plot(g.n, g.brier, color=C[k], lw=2, marker='o', ms=5, mec='white', mew=1, label=N[k])
    a.set_xscale('log'); a.set_xticks([200, 500, 1500, 5000], ['200', '500', '1500', '5000']); a.minorticks_off(); a.set_title(MT[m]); a.set_xlabel('Sample size n')
ax[0].set_ylabel('Brier loss (lower is better)'); ax[0].set_ylim(0); f.legend(*ax[0].get_legend_handles_labels(), loc='upper center', ncol=4, bbox_to_anchor=(.5, 1.1)); save(f, 'fig1_brier_by_n')
# 2 reliability, MNAR
d = pd.read_csv('results/audit2/reliability_ci.csv')
def rel(a, m, k, ylab=False):
    a.plot([0, 1], [0, 1], color=SUB, lw=1.5, ls=(0, (6, 4)))
    for n, ls, mk in ((200, ':', 's'), (5000, '-', 'o')): g = d[(d.mech == m) & (d.method == k) & (d.n == n) & (d.N >= 10)]; a.vlines(g.conf+(.006 if n == 200 else -.006), g.lo, g.hi, color=C[k], lw=1.1, alpha=.65); a.plot(g.conf, g.acc, color=C[k], lw=2, ls=ls, marker=mk, ms=5.5, mec='white', mew=1, label=f'n = {n:,}')
    a.set_xlim(-.03, 1.03); a.set_ylim(-.03, 1.03)
f, ax = plt.subplots(1, 3, figsize=(9, 3.3), sharey=True)
for a, k in zip(ax, ('LD', 'MI', 'MLINGAM')): rel(a, 'MNAR', k); a.set_title(N[k]); a.set_xlabel('Reported edge confidence'); a.legend(loc='upper left')
ax[0].set_ylabel('Share of edges that are real'); save(f, 'fig2_reliability_mnar')
f, ax = plt.subplots(3, 4, figsize=(10, 7.6), sharey=True, sharex=True)
for i, k in enumerate(('LD', 'MI', 'MLINGAM')):
    for j, m in enumerate(MT): rel(ax[i, j], m, k); ax[0, j].set_title(MT[m]); ax[2, j].set_xlabel('Reported edge confidence')
    ax[i, 0].set_ylabel(N[k]+':\nshare real'); ax[i, 0].legend(loc='lower right', fontsize=7.5, borderaxespad=.1)
save(f, 'figS_reliability_all')
# 3 overconfidence gap by n under MNAR: raw, pooled isotonic, context-aware
o = pd.read_csv('results/official/explore_conditional_calibration.csv')
f, ax = plt.subplots(1, 3, figsize=(9, 3), sharey=True)
for a, c, t in zip(ax, ('gap_raw', 'gap_iso', 'gap_aware'), ('Raw confidence', 'Score-only recalibration', 'Context-aware recalibration')):
    a.axhline(0, color=SUB, lw=1.5, ls=(0, (6, 4)))
    for k in ('LD', 'MI', 'MLINGAM'): g = o[o.method == k]; a.plot(g.n, g[c], color=C[k], lw=2, marker='o', ms=5.5, mec='white', mew=1, label=N[k])
    a.set_xscale('log'); a.set_xticks([200, 500, 1500, 5000], ['200', '500', '1500', '5000']); a.minorticks_off(); a.set_title(t); a.set_xlabel('Sample size n')
ax[0].set_ylabel('Mean confidence minus share real'); ax[0].set_ylim(-.14, .16); f.legend(*ax[0].get_legend_handles_labels(), loc='upper center', ncol=3, bbox_to_anchor=(.5, 1.08)); save(f, 'fig3_gap_by_n')
# 4 dengue edges
t = pd.read_csv('results/official/bd_edges.csv'); t = t[t.setting == 'main']; t['edge'] = t.frm+' → '+t.to; o = t[t.method == 'MLINGAM'].set_index('edge').conf; top = t.groupby('edge').conf.max().sort_values(ascending=False).head(12).index; top = o.loc[top].sort_values().index
f, ax = plt.subplots(figsize=(6.5, 4.2)); ax = [ax]
for a, col, ttl in zip(ax, ('conf',), ('',)):
    for k, m, dy in (('LD', 'LD', .22), ('MI', 'MI+', 0), ('MLINGAM', 'MLINGAM', -.22)):
        q = t[t.method == m].set_index('edge').loc[top]; a.scatter(q[col], np.arange(len(top))+dy, s=42, color=C[k], edgecolor='white', lw=1, label={'LD': 'Listwise deletion', 'MI': 'Imputation + auxiliaries', 'MLINGAM': 'm-LiNGAM'}[k], zorder=3)
    a.axvline(.5, color=SUB, lw=1.5, ls=(0, (6, 4)), zorder=1); a.set_xlim(0, 1.02); a.set_title(ttl); a.set_xlabel('Share of bootstrap samples with the edge')
ax[0].set_yticks(range(len(top)), [e+('  (known false)' if e.endswith('Age') else '') for e in top]); f.legend(*ax[0].get_legend_handles_labels(), loc='upper center', ncol=3, bbox_to_anchor=(.5, 1.02)); save(f, 'fig4_dengue_edges')
# 5 robustness scenarios: Brier by n
x = pd.read_csv('results/official/ext_cells.csv'); x = x[x.part == 'A']; ST = {'BASE': 'Base design, new graphs', 'P12': '12 variables', 'WEAK': 'Weak non-Gaussianity', 'CONF': 'Hidden confounder'}
f, ax = plt.subplots(1, 4, figsize=(10, 2.9), sharey=True)
for a, s in zip(ax, ST):
    for k in C: g = x[(x.scenario == s) & (x.method == k)].sort_values('n'); a.plot(g.n, g.brier, color=C[k], lw=2, marker='o', ms=5, mec='white', mew=1, label=N[k])
    a.set_xscale('log'); a.set_xticks([500, 1500, 5000], ['500', '1500', '5000']); a.minorticks_off(); a.set_title(ST[s]); a.set_xlabel('Sample size n')
ax[0].set_ylabel('Brier loss (lower is better)'); ax[0].set_ylim(0); f.legend(*ax[0].get_legend_handles_labels(), loc='upper center', ncol=4, bbox_to_anchor=(.5, 1.1)); save(f, 'fig5_robustness')
print('figures written')
