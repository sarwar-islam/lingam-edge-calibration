"""Pre-specified analysis. Usage: analyze.py <glob of pickles> <outdir>"""
import sys, glob, json, warnings; import numpy as np, pandas as pd
from scipy.stats import wilcoxon, mannwhitneyu
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
warnings.filterwarnings('ignore')
files, out = sorted(glob.glob(sys.argv[1])), sys.argv[2]
d = pd.concat([pd.read_pickle(f) for f in files], ignore_index=True)
KEY = ['n', 'mech', 'rate', 'rep']; ORD = ['FULL', 'LD', 'MI', 'MLINGAM', 'MLINGAM-O']; rng = np.random.default_rng(0)
ORD = [m for m in ORD if m in set(d.method)]; d['brier'] = (d.conf-d.y)**2; d['brier_thr'] = (d.conf_thr-d.y)**2

def ece(c, y, k=10):
    b = np.minimum((c*k).astype(int), k-1); N = np.bincount(b, minlength=k); g = np.bincount(b, c-y, k)
    return np.abs(g).sum()/N.sum()
def suff(g, col='conf', k=10):           # per-dataset sufficient statistics so graph resampling is cheap
    c, y = g[col].values, g.y.values; b = np.minimum((c*k).astype(int), k-1); r = g.groupby(KEY).ngroup().values; R = r.max()+1
    N = np.zeros((R, k)); G = N.copy(); np.add.at(N, (r, b), 1); np.add.at(G, (r, b), c-y); return N, G
def ece_ci(g, col='conf', B=1000):
    N, G = suff(g, col); w = rng.multinomial(len(N), np.full(len(N), 1/len(N)), B)
    e = np.abs(w@G).sum(1)/(w@N).sum(1); hi = (w@G)[:, 5:].sum(1)/np.maximum((w@N)[:, 5:].sum(1), 1)
    return [np.abs(G.sum(0)).sum()/N.sum(), *np.quantile(e, [.025, .975]), G[:, 5:].sum()/max(N[:, 5:].sum(), 1), *np.quantile(hi, [.025, .975])]
def shd(g):                              # at 0.5: missing, extra, reversed each count once
    h = (g.conf >= .5).astype(int); t = g.assign(h=h, e=(h != g.y), a=g[['to', 'frm']].min(axis=1), b=g[['to', 'frm']].max(axis=1))
    return t.groupby(KEY+['a', 'b']).e.max().groupby(KEY).sum().mean()

rows = []
for k, g in d.groupby(['n', 'mech', 'rate', 'method']):
    s = g.conf >= .5
    rows.append([*k, g.brier.mean(), *ece_ci(g), ece_ci(g, 'conf_thr', 10)[0], g.brier_thr.mean(), s.mean()*30, g.y[s].mean(), g.conf[g.y == 1].mean(), shd(g), g.cc.mean()])
C = ['n', 'mech', 'rate', 'method', 'brier', 'ece', 'ece_lo', 'ece_hi', 'gap', 'gap_lo', 'gap_hi', 'ece_thr', 'brier_thr', 'n_sel', 'precision', 'mean_conf_true', 'shd', 'cc']
cells = pd.DataFrame(rows, columns=C); cells.to_csv(f'{out}/cells.csv', index=False)

W = d.groupby(KEY+['method']).brier.mean().unstack('method').reset_index(); tests = []
def T(h, name, a, b, unpaired=False):    # one-sided: a > b
    p = mannwhitneyu(a, b, alternative='greater').pvalue if unpaired else wilcoxon(a, b, alternative='greater').pvalue
    diff = np.mean(a)-np.mean(b)
    bs = [np.mean(rng.choice(a, len(a)))-np.mean(rng.choice(b, len(b))) for _ in range(2000)] if unpaired else rng.choice(np.asarray(a)-np.asarray(b), (2000, len(a))).mean(1)
    tests.append([h, name, len(a), diff, *np.quantile(bs, [.025, .975]), p])
M = W[W.mech == 'MNAR']; Z = W[W.mech == 'SELF']; M5, M2 = M[M.n == M.n.max()], M[M.n == M.n.min()]
T('H1', 'MNAR: LD > FULL', M.LD, M.FULL); T('H1', 'MNAR: MI > FULL', M.MI, M.FULL)
T('H2', 'MNAR: LD > MLINGAM', M.LD, M.MLINGAM)
T('H3', 'MNAR, largest n: LD excess > 0', M5.LD, M5.FULL); T('H3', 'MNAR, largest n: LD > MLINGAM', M5.LD, M5.MLINGAM)
T('H3', 'MNAR: MLINGAM excess at smallest n > at largest n', (M2.MLINGAM-M2.FULL).values, (M5.MLINGAM-M5.FULL).values, True)
T('H5', 'Advantage (LD-MLINGAM): MNAR > SELF', (M.LD-M.MLINGAM).values, (Z.LD-Z.MLINGAM).values, True)

# recalibration, two-fold by replicate (graphs are disjoint)
lg = lambda c: np.log((c+.005)/(1.01-c-.005+.0)); eps = 1e-3
def feats(g): s = lg(g.conf.values); n = np.log(g.n.values); m = 1-g.cc.values; return np.c_[s, n, m, s*n, s*m]
def fit_pred(tr, te):
    P = {'raw': te.conf.values}
    P['platt'] = LogisticRegression(C=1e3).fit(lg(tr.conf.values)[:, None], tr.y).predict_proba(lg(te.conf.values)[:, None])[:, 1]
    P['isotonic'] = IsotonicRegression(out_of_bounds='clip').fit(tr.conf, tr.y).predict(te.conf.values)
    F = feats(tr); mu, sd = F.mean(0), F.std(0)
    P['aware'] = LogisticRegression(C=1e3, max_iter=500).fit((F-mu)/sd, tr.y).predict_proba((feats(te)-mu)/sd)[:, 1]
    return P
rec = []; half = d.rep.max()//2+1
for m in ORD:
    g = d[d.method == m]
    parts = [(g[g.rep < half], g[g.rep >= half]), (g[g.rep >= half], g[g.rep < half])]
    for name, tf in (('all->all', lambda a, b: (a, b)), ('MCAR+MAR->MNAR+SELF', lambda a, b: (a[a.mech.isin(['MCAR', 'MAR'])], b[b.mech.isin(['MNAR', 'SELF'])]))):
        o = []
        for a, b in parts: tr, te = tf(a, b); o.append(te[KEY+['y']].assign(**fit_pred(tr, te)))
        o = pd.concat(o); pl = {}
        for c in ('raw', 'platt', 'isotonic', 'aware'):
            q = np.clip(o[c], eps, 1-eps); L = -(o.y*np.log(q)+(1-o.y)*np.log(1-q)); pl[c] = L.groupby([o[k] for k in KEY]).mean()
            e = ece_ci(o, c); rec.append([name, m, c, *e, ((o[c]-o.y)**2).mean(), L.mean()])
        if m == 'MLINGAM' and name == 'all->all':
            T('H4', 'MLINGAM log loss: raw > isotonic', pl['raw'].values, pl['isotonic'].values); T('H4', 'MLINGAM log loss: platt > aware', pl['platt'].values, pl['aware'].values)
        if m == 'LD' and name == 'all->all':
            T('H4', 'LD log loss: raw > isotonic', pl['raw'].values, pl['isotonic'].values); T('H4', 'LD log loss: platt > aware', pl['platt'].values, pl['aware'].values)
pd.DataFrame(rec, columns=['setting', 'method', 'calibrator', 'ece', 'ece_lo', 'ece_hi', 'gap', 'gap_lo', 'gap_hi', 'brier', 'logloss']).to_csv(f'{out}/recalibration.csv', index=False)
t = pd.DataFrame(tests, columns=['H', 'contrast', 'N', 'mean_diff', 'lo', 'hi', 'p']); o = np.argsort(t.p.values); a = np.maximum.accumulate(t.p.values[o]*(len(t)-np.arange(len(t))))
t.loc[t.index[o], 'p_holm'] = np.minimum(a, 1); t.to_csv(f'{out}/tests.csv', index=False)

# reliability table (pooled over rates and n) and orientation split
d['bin'] = np.minimum((d.conf*10).astype(int), 9)
d.groupby(['mech', 'method', 'bin']).agg(conf=('conf', 'mean'), acc=('y', 'mean'), adj=('adj', 'mean'), N=('y', 'size')).reset_index().to_csv(f'{out}/reliability.csv', index=False)
pd.set_option('display.width', 220, 'display.max_rows', 200, 'display.max_columns', 30)
if __name__ == '__main__':
    print(t.round(4).to_string()); print(cells.groupby(['mech', 'method'])[['brier', 'ece', 'gap', 'precision', 'n_sel', 'shd', 'ece_thr', 'brier_thr', 'cc']].mean().round(3))
    print(cells[cells.mech == 'MNAR'].pivot_table(index=['rate', 'n'], columns='method', values=['brier', 'ece', 'gap']).round(3).to_string())
    print(pd.read_csv(f'{out}/recalibration.csv').round(4).to_string())
