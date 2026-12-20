"""Amendment 2 analysis. Calibrators trained once on the main study, applied unchanged."""
import sys, glob, warnings; warnings.filterwarnings('ignore'); import numpy as np, pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu
from sklearn.isotonic import IsotonicRegression; from sklearn.linear_model import LogisticRegression
src, out = sys.argv[1], sys.argv[2]; rng = np.random.default_rng(3); MM = ('LD', 'MI', 'MLINGAM')
d = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(src))], ignore_index=True); tr = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(sys.argv[3] if len(sys.argv) > 3 else 'results/edges_*_100x100.pkl'))], ignore_index=True)
lg = lambda c: np.log((c+.005)/(1.005-c))
def feats(g): s = lg(g.conf.values); n = np.log(g.n.values); m = 1-g.cc.values; return np.c_[s, n, m, s*n, s*m]
P = []
for m in ('FULL',)+MM:
    a, b = tr[tr.method == m], d[d.method == m]; F = feats(a); mu, sd = F.mean(0), F.std(0)
    P.append(b.assign(iso=IsotonicRegression(out_of_bounds='clip').fit(a.conf, a.y).predict(b.conf.values), aware=LogisticRegression(C=1e3, max_iter=500).fit((F-mu)/sd, a.y).predict_proba((feats(b)-mu)/sd)[:, 1]))
d = pd.concat(P); D = ['part', 'scenario', 'n', 'mech', 'rep']; d['b'] = (d.conf-d.y)**2
for c in ('conf', 'iso', 'aware'): q = np.clip(d[c], 1e-3, 1-1e-3); d['ll_'+c] = -(d.y*np.log(q)+(1-d.y)*np.log(1-q))
def cal(g, c):
    k = np.minimum((g[c]*10).astype(int), 9); s = g[c] >= .5; return (g[c]-g.y).groupby(k).sum().abs().sum()/len(g), (g[c]-g.y)[s].mean()
R = []
for k, g in d.groupby(['part', 'scenario', 'n', 'mech', 'method']):
    r = [*k, g.b.mean(), g.y[g.conf >= .5].mean()]
    for c in ('conf', 'iso', 'aware'): r += [*cal(g, c), g['ll_'+c].mean()]
    R.append(r)
R = pd.DataFrame(R, columns=['part', 'scenario', 'n', 'mech', 'method', 'brier', 'precision']+[x+'_'+c for c in ('raw', 'iso', 'aware') for x in ('ece', 'gap', 'logloss')]); R.to_csv(f'{out}/ext_cells.csv', index=False)
W = d.groupby(D+['method'])[['b', 'll_conf', 'll_iso', 'll_aware']].mean().unstack(); sel = d[d.conf >= .5]; gap = (sel.conf-sel.y).groupby([sel[k] for k in D+['method']]).mean().unstack(); T = []
def add(h, name, a, b, paired=True):
    a, b = np.asarray(a.dropna()) if not paired else np.asarray(a), np.asarray(b.dropna()) if not paired else np.asarray(b)
    p = wilcoxon(a, b, alternative='greater').pvalue if paired else mannwhitneyu(a, b, alternative='greater').pvalue
    bs = rng.choice(a-b, (2000, len(a))).mean(1) if paired else rng.choice(a, (2000, len(a))).mean(1)-rng.choice(b, (2000, len(b))).mean(1); T.append([h, name, len(a), a.mean()-b.mean(), *np.quantile(bs, [.025, .975]), p])
for s in ('BASE', 'P12', 'WEAK', 'CONF'):
    x = lambda n: W.loc[('A', s, n)]; add('R1', f'{s}, n=500: MLINGAM > LD', x(500)[('b', 'MLINGAM')], x(500)[('b', 'LD')]); add('R2', f'{s}, n=5000: LD > MLINGAM', x(5000)[('b', 'LD')], x(5000)[('b', 'MLINGAM')])
    add('R3', f'{s}: LD gap n=5000 > n=500', gap.loc[('A', s, 5000)]['LD'], gap.loc[('A', s, 500)]['LD'], False)
for m in MM: x = W.loc['B']; add('R4', f'unseen n and rate, {m}: isotonic > aware', x[('ll_iso', m)], x[('ll_aware', m)])
for s in ('P12', 'WEAK', 'CONF'):
    for m in MM: x = W.loc[('A', s)]; add('R5', f'{s}, {m}: raw > aware', x[('ll_conf', m)], x[('ll_aware', m)])
T = pd.DataFrame(T, columns=['H', 'contrast', 'N', 'mean_diff', 'lo', 'hi', 'p']); o = np.argsort(T.p.values); h = np.maximum.accumulate(T.p.values[o]*(len(T)-np.arange(len(T)))); T.loc[T.index[o], 'p_holm'] = np.minimum(h, 1); T['supported'] = (T.p_holm < .05) & (T.mean_diff > 0); T.to_csv(f'{out}/ext_tests.csv', index=False)
pd.set_option('display.width', 220, 'display.max_rows', 200, 'display.max_columns', 30); print(T.round(4).to_string()); print(R.round(3).to_string())
