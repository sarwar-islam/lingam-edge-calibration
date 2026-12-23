"""Second audit: recomputes the main numbers from the raw edge files with code that shares nothing with analyze.py. Output: results/audit2/verify_*.csv"""
import glob, os, numpy as np, pandas as pd; from scipy.stats import wilcoxon, mannwhitneyu
os.makedirs('results/audit2', exist_ok=True); rng = np.random.default_rng(2026); d = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob('results/official/parts/main_*.pkl'))], ignore_index=True); K = ['mech', 'n', 'rate', 'rep']
d['loss'] = (d.conf-d.y)**2; W = d.pivot_table(index=K, columns='method', values='loss', aggfunc='mean'); print('datasets', len(W), 'edges per dataset', len(d)/len(W)/4, 'failed fits', d.groupby(K+['method']).fail.first().sum())
def ci(x, y=None, B=20000):
    f = lambda v: np.concatenate([v[rng.integers(0, len(v), (2000, len(v)))].mean(1) for _ in range(B//2000)]); b = f(x)-(0 if y is None else f(y)); return np.quantile(b, [.025, .975])
R = []
def add(h, x, y=None):
    x = np.asarray(x, float); l, u = ci(x, None if y is None else np.asarray(y, float)); p = wilcoxon(x, alternative='greater').pvalue if y is None else mannwhitneyu(x, y, alternative='greater').pvalue; R.append(dict(test=h, N=len(x), mean=x.mean()-(0 if y is None else np.mean(y)), lo=l, hi=u, p=p, p_two=wilcoxon(x).pvalue if y is None else mannwhitneyu(x, y).pvalue, median=np.median(x), share=(x > 0).mean(), p_ttest_like=np.mean(x)/(x.std(ddof=1)/len(x)**.5) if y is None else np.nan))
M, S = W.loc['MNAR'], W.loc['SELF']; a, b = M.loc[5000], M.loc[200]
add('H1 LD-FULL', M.LD-M.FULL); add('H1 MI-FULL', M.MI-M.FULL); add('H2 LD-mL', M.LD-M.MLINGAM); add('H3 LD-FULL 5000', a.LD-a.FULL); add('H3 LD-mL 5000', a.LD-a.MLINGAM); add('H3 mL excess', b.MLINGAM-b.FULL, a.MLINGAM-a.FULL); add('H5', M.LD-M.MLINGAM, S.LD-S.MLINGAM)
v = pd.DataFrame(R); t = pd.read_csv('results/official/tests.csv').iloc[:7]; v['paper_mean'], v['paper_p'] = t.mean_diff.values, t.p.values; print(v.round(5).to_string()); v.to_csv('results/audit2/verify_tests.csv', index=False)
print('\nH2 by n and rate'); R = []
for (n, r), g in M.groupby(level=[0, 1]): add(f'{n} {r}', g.LD-g.MLINGAM)
for n in (200, 500, 1500, 5000): add(f'{n} both', M.loc[n].LD-M.loc[n].MLINGAM)
add('500 and above', M[M.index.get_level_values(0) > 200].LD-M[M.index.get_level_values(0) > 200].MLINGAM); h = pd.DataFrame(R); h.to_csv('results/audit2/verify_h2.csv', index=False); print(h[['test', 'N', 'mean', 'lo', 'hi', 'median', 'share', 'p_two']].round(4).to_string())
q = d[(d.mech == 'MNAR') & (d.n == 5000) & (d.conf >= .5)]; print('\nselected edges n=5000 MNAR'); print(q.groupby(['rate', 'method']).agg(selected=('y', 'size'), false=('y', lambda y: (1-y).sum()), conf=('conf', 'mean'), prec=('y', 'mean'), hi_false=('conf', lambda c: ((c >= .9) & (q.loc[c.index, 'y'] == 0)).sum())).round(3).to_string())
g = d[(d.mech == 'MNAR') & (d.n == 5000) & (d.rate == .3) & (d.method == 'LD') & d.conf.between(.5, .9, inclusive='left')]; print('LD .5-.9 share real', len(g), round(g.y.mean(), 3), 'reversed among false', round(g[g.y == 0].adj.mean(), 3))
print('\nInflation of the Brier loss from 100 bootstrap samples: mean c(1-c)/(B-1)'); d['infl'] = d.conf*(1-d.conf)/99; print(d[d.mech == 'MNAR'].pivot_table(index='n', columns='method', values=['infl', 'loss']).round(5).to_string())
