"""Exploratory (not pre-specified): effects by n, very confident false edges, calibration within cells after pooled recalibration."""
import sys, glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
SRC, OUT = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ('results/edges_*_100x100.pkl', 'results')
d = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(SRC))], ignore_index=True); K = ['n', 'mech', 'rate', 'rep']; d['b'] = (d.conf-d.y)**2; rng = np.random.default_rng(1)
W = d.groupby(K+['method']).b.mean().unstack().reset_index(); M = W[W.mech == 'MNAR']; R = []
for n, g in M.groupby('n'):
    for a, b in ((('LD', 'MLINGAM'), ('MI', 'MLINGAM')) if 'MLINGAM-O' not in g else (('LD', 'MLINGAM'), ('MI', 'MLINGAM'), ('LD', 'MI'), ('MLINGAM-O', 'MLINGAM'))):
        x = (g[a]-g[b]).values; q = np.quantile(rng.choice(x, (2000, len(x))).mean(1), [.025, .975]); R.append([n, f'{a} - {b}', x.mean(), *q, wilcoxon(x).pvalue])
R = pd.DataFrame(R, columns=['n', 'contrast', 'diff', 'lo', 'hi', 'p_two_sided']); o = R.p_two_sided.argsort().values; h = np.maximum.accumulate(R.p_two_sided.values[o]*(len(R)-np.arange(len(R)))); R.loc[R.index[o], 'p_holm'] = np.minimum(h, 1); R.to_csv(OUT+'/explore_by_n.csv', index=False); print(R.round(4).to_string())
s = d[(d.mech == 'MNAR') & (d.rate == .3) & d.method.isin(['FULL', 'LD', 'MI', 'MLINGAM'])]; h = s[s.conf >= .9]
F = h.groupby(['method', 'n']).agg(edges=('y', 'size'), false=('y', lambda y: (1-y).sum())).reset_index(); F['false_per_100_graphs'] = F.false; F['share_false'] = F.false/F.edges; F.to_csv(OUT+'/explore_confident_false.csv', index=False); print('confidence >= .9, MNAR 30%'); print(F.pivot(index='n', columns='method', values=['false', 'share_false']).round(3).to_string())
lg = lambda c: np.log((c+.005)/(1.005-c))
def feats(g): s = lg(g.conf.values); n = np.log(g.n.values); m = 1-g.cc.values; return np.c_[s, n, m, s*n, s*m]
out = []
for m in ('LD', 'MI', 'MLINGAM'):
    g = d[d.method == m]; P = []
    for tr, te in ((g[g.rep < 50], g[g.rep >= 50]), (g[g.rep >= 50], g[g.rep < 50])):
        f = IsotonicRegression(out_of_bounds='clip').fit(tr.conf, tr.y); X = feats(tr); mu, sd = X.mean(0), X.std(0); L = LogisticRegression(C=1e3, max_iter=500).fit((X-mu)/sd, tr.y)
        P.append(te.assign(iso=f.predict(te.conf.values), aware=L.predict_proba((feats(te)-mu)/sd)[:, 1]))
    P = pd.concat(P)
    for n, q in P[P.mech == 'MNAR'].groupby('n'):
        r = [m, n]
        for c in ('conf', 'iso', 'aware'):
            b = np.minimum((q[c]*10).astype(int), 9); r += [(q[c]-q.y).groupby(b).sum().abs().sum()/len(q), (q[c]-q.y)[q[c] >= .5].mean()]
        out.append(r)
O = pd.DataFrame(out, columns=['method', 'n', 'ece_raw', 'gap_raw', 'ece_iso', 'gap_iso', 'ece_aware', 'gap_aware']); O.to_csv(OUT+'/explore_conditional_calibration.csv', index=False); print(O.round(3).to_string())
