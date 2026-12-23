"""Amendment 4 analysis. Confirmatory M1-M3 (10 tests), effect sizes for all main comparisons, ablation, Monte Carlo errors. Output: results/audit/*.csv"""
import glob, os, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy.stats import wilcoxon
rng = np.random.default_rng(7); O = 'results/audit/'; rd = lambda g: pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(g))], ignore_index=True)
ci = lambda x: np.quantile(rng.choice(x, (4000, len(x))).mean(1), [.025, .975]); cim = lambda x: np.quantile(np.median(rng.choice(x, (4000, len(x))), axis=1), [.025, .975])
def eff(x, alt='two-sided'):
    """x: paired differences per graph. dz = mean/SD; rb = matched-pairs rank-biserial correlation."""
    x = np.asarray(x, float); nz = x[x != 0]; z = len(nz) == 0; sd = x.std(ddof=1); r = pd.Series(np.abs(nz)).rank().values; l, h = ci(x); a, b = cim(x)
    return dict(N=len(x), mean=x.mean(), lo=l, hi=h, mcse=x.std(ddof=1)/len(x)**.5, median=np.median(x), med_lo=a, med_hi=b, dz=0. if z else x.mean()/sd, rank_biserial=(r[nz > 0].sum()-r[nz < 0].sum())/max(r.sum(), 1), share_pos=(x > 0).mean(), share_tie=(x == 0).mean(), p=1. if z else wilcoxon(x, alternative=alt).pvalue)
def holm(T): o = np.argsort(T.p.values); T.loc[T.index[o], 'p_holm'] = np.minimum(np.maximum.accumulate(T.p.values[o]*(len(T)-np.arange(len(T)))), 1); return T
def shd(g):
    p = int(g['to'].max())+1; a = np.minimum(g['to'], g.frm)*p+np.maximum(g['to'], g.frm); e = ((g.conf >= .5).astype(int) != g.y); return e.groupby(a).max().sum()
K = ['design', 'n', 'mech', 'rate', 'rep']
def prep(d):
    d['b'] = (d.conf-d.y)**2; s = d.conf >= .5; d['fp'] = s & (d.y == 0); d['fn'] = ~s & (d.y == 1); d['hfp'] = (d.conf >= .9) & (d.y == 0)
    W = d.groupby(K+['method']).agg(brier=('b', 'mean'), fp=('fp', 'sum'), fn=('fn', 'sum'), hfp=('hfp', 'sum'), cc=('cc', 'first'), fail=('fail', 'first')).reset_index(); g = (d.conf-d.y)[s].groupby([d[k][s] for k in K+['method']]).agg(gap='mean', nsel='size').reset_index(); W = W.merge(g, how='left', on=K+['method'])
    c = d.sort_values(K+['method']); p = c.groupby(K+['method'], sort=False).apply(shd).rename('shd').reset_index(); return W.merge(p, on=K+['method'])
# 1. effect sizes, main study and extension
m = rd('results/official/parts/main_*.pkl'); W = m.assign(b=(m.conf-m.y)**2).groupby(['mech', 'n', 'rate', 'rep', 'method']).b.mean().unstack(); R = []
for mech in ('MCAR', 'MAR', 'MNAR', 'SELF'):
    for n in (200, 500, 1500, 5000, 'all'):
        q = W.loc[mech] if n == 'all' else W.loc[(mech, n)]
        for a, b in (('LD', 'FULL'), ('MI', 'FULL'), ('MLINGAM', 'FULL'), ('LD', 'MLINGAM'), ('MI', 'MLINGAM'), ('MI', 'LD')): R.append(dict(mech=mech, n=n, contrast=f'{a} - {b}', **eff(q[a]-q[b])))
pd.DataFrame(R).to_csv(O+'effects_main.csv', index=False)
x = rd('results/official/parts/ext_*.pkl'); X = x.assign(b=(x.conf-x.y)**2).groupby(['part', 'scenario', 'n', 'mech', 'rep', 'method']).b.mean().unstack(); R = []
for k, q in X.groupby(level=[0, 1, 2, 3]):
    for a, b in (('LD', 'MLINGAM'), ('MI', 'MLINGAM'), ('LD', 'MI')): R.append(dict(zip(('part', 'scenario', 'n', 'mech'), k), contrast=f'{a} - {b}', **eff(q[a]-q[b])))
pd.DataFrame(R).to_csv(O+'effects_ext.csv', index=False)
# 2. structure, severity, generalisation
S = prep(rd(O+'parts/std_*.pkl')); S.to_pickle(O+'std_perdataset.pkl'); C = []
raw = rd(O+'parts/std_*.pkl')
import audit_cal as AC
for k, g in raw.groupby(['design', 'n', 'mech', 'rate', 'method']):
    w = S[(S[['design', 'n', 'mech', 'rate', 'method']] == list(k)).all(axis=1)]; M = AC.metrics(g.conf, g.y); C.append(dict(zip(('design', 'n', 'mech', 'rate', 'method'), k), graphs=len(w), brier_se=w.brier.std()/len(w)**.5, shd=w.shd.mean(), fp=w.fp.mean(), fn=w.fn.mean(), hfp100=w.hfp.mean()*100, cc=w.cc.mean(), fail=w.fail.sum(), **M))
pd.DataFrame(C).to_csv(O+'structure_cells.csv', index=False)
B = S.set_index(K+['method']).brier.unstack(); R = []
for k, q in B.groupby(level=[0, 1, 2, 3]):
    for a, b in (('LD', 'FULL'), ('MI', 'FULL'), ('MLINGAM', 'FULL'), ('LD', 'MLINGAM'), ('MI', 'MLINGAM'), ('LD', 'MI'), ('MI', 'MI+U')):
        if b in q and q[b].notna().all(): R.append(dict(zip(('design', 'n', 'mech', 'rate'), k), contrast=f'{a} - {b}', **eff(q[a]-q[b])))
pd.DataFrame(R).to_csv(O+'structure_effects.csv', index=False)
# 3. confirmatory family
T = []; e = lambda mech: (lambda q: (q.MI-q.FULL).values)(B.loc[('BASE', 5000, mech, .3)])
for c in 'BCD': T.append(dict(H='M1', contrast=f'MI excess loss, n = 5000: {c} minus A', **eff(e(c)-e('A'), 'greater')))
G = S[(S.design == 'BASE') & (S.rate == .3) & (S.method == 'LD')].set_index(['mech', 'n', 'rep']).gap
for c in 'ABCD': T.append(dict(H='M2', contrast=f'LD gap, {c}: n = 5000 minus 500', **eff((G.loc[(c, 5000)]-G.loc[(c, 500)]).dropna(), 'greater')))
A = prep(rd(O+'parts/abl_*.pkl')); A.to_pickle(O+'abl_perdataset.pkl'); AB = A.set_index(['n', 'rep', 'method']).brier.unstack()
for v in ('W.P', 'P.T', 'W.T'): q = AB.loc[5000]; T.append(dict(H='M3', contrast=f'n = 5000: P.P minus {v}', **eff(q['P.P']-q[v], 'greater')))
T = holm(pd.DataFrame(T)); T['supported'] = (T.p_holm < .05) & (T.lo > 0); T.to_csv(O+'tests_M.csv', index=False)
# 4. ablation: all variants on the same 100 graphs, with the package LD, MI and full data from the structure runs
r2 = raw[(raw.design == 'BASE') & (raw.mech == 'A') & (raw.rate == .3) & (raw.rep < 100)]; ab = pd.concat([rd(O+'parts/abl_*.pkl'), r2.assign(method=r2.method.replace({'LD': 'LD.P', 'MI': 'MI.P', 'FULL': 'FULL.P', 'MLINGAM': 'P.P(check)'}))]); Q = prep(ab); R = []
for (n, v), g in ab.groupby(['n', 'method']): w = Q[(Q.n == n) & (Q.method == v)]; R.append(dict(n=n, variant=v, brier_se=w.brier.std()/len(w)**.5, shd=w.shd.mean(), fp=w.fp.mean(), fn=w.fn.mean(), fail=w.fail.sum(), **AC.metrics(g.conf, g.y)))
pd.DataFrame(R).to_csv(O+'ablation_cells.csv', index=False); QB = Q.set_index(['n', 'rep', 'method']).brier.unstack(); R = []
for n in (500, 1500, 5000):
    for a, b in (('P.P', 'U.P'), ('P.P', 'W.P'), ('U.P', 'W.P'), ('P.P', 'T.P'), ('P.T', 'U.T'), ('P.T', 'W.T'), ('U.T', 'W.T'), ('W.T', 'T.T'), ('P.P', 'P.T'), ('U.P', 'U.T'), ('W.P', 'W.T'), ('T.P', 'T.T'), ('P.P', 'W.T'), ('W.T-nocap', 'W.T'), ('LD.P', 'LD.T'), ('MI.P', 'MI.T'), ('LD.P', 'LD-half'), ('MI.P', 'MI-half'), ('P.P', 'ML-half')): R.append(dict(n=n, contrast=f'{a} - {b}', **eff(QB.loc[n][a]-QB.loc[n][b])))
pd.DataFrame(R).to_csv(O+'ablation_effects.csv', index=False)
pd.set_option('display.width', 230, 'display.max_columns', 40, 'display.max_rows', 300); P = lambda t: print(t.round(4).to_string())
P(T); c = pd.DataFrame(C); P(c.pivot_table(index=['design', 'rate', 'n', 'mech'], columns='method', values='brier')); P(c.pivot_table(index=['design', 'rate', 'n', 'mech'], columns='method', values='gap')); a = pd.read_csv(O+'ablation_cells.csv'); P(a.pivot(index='variant', columns='n', values=['brier', 'gap', 'shd'])); P(pd.read_csv(O+'ablation_effects.csv')[['n', 'contrast', 'mean', 'lo', 'hi', 'median', 'share_pos', 'p']]); P(pd.read_csv(O+'structure_effects.csv')[['design', 'n', 'mech', 'rate', 'contrast', 'mean', 'lo', 'hi', 'median', 'share_pos', 'p']])
