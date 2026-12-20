import sys, os; sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, lingam, core, simulate as S
rng = np.random.default_rng(1); same = 0
for k in range(30):
    B, X, Y, po = S.make(1000, 'MNAR', .3, rng); m = lingam.DirectLiNGAM().fit(X)
    same += list(m.causal_order_) == core.order(X, np.full(1000, 1e-3))
print('causal order identical to lingam package:', same, '/ 30')
e = {k: [] for k in ('FULL', 'LD', 'MLINGAM', 'MLINGAM-O', 'MI')}; cor = []
for k in range(20):
    B, X, Y, po = S.make(50000, 'MNAR', .3, rng); cc = ~np.isnan(Y).any(1); w = core.est_weights(Y); cor.append(np.corrcoef(np.log(w), -np.log(po[cc]))[0, 1])
    for m, o in (('FULL', core.fit(X)), ('LD', core.fit(X[cc])), ('MLINGAM', core.fit(X[cc], w)), ('MLINGAM-O', core.fit(X[cc], 1/po[cc])), ('MI', core.fit(core.impute(Y, rng)))): e[m].append(np.abs(o[0]-B).max())
print('log-weight correlation est vs true (min, median):', np.min(cor).round(3), np.median(cor).round(3))
print('max coef error at n=50000 (median, mean):', {k: (round(np.median(v), 3), round(np.mean(v), 3)) for k, v in e.items()})
