"""Amendment 3, dengue application with the published estimator. Stages: match [graphs], real, report. Same data, graphs and folds as application_bd.py."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import official as O, application_bd as A, load_bd, numpy as np, pandas as pd, core
from joblib import Parallel, delayed
from scipy.optimize import brentq
P, I, J, OUT = A.P, A.I, A.J, 'results/official'; MM = ['LD', 'MI', 'MI+', 'MLINGAM']
def matched(k, Z, miss):
    """Same generator and seed as application_bd.match_job, data part only (checked in test_official_app)."""
    got = {}
    def grab(Y, aux, m, rng, nb): got['Y'] = Y; return np.zeros((P, P))
    old, A.boot = A.boot, grab
    try: d = A.match_job(k, Z, miss, 1)
    finally: A.boot = old
    return got['Y'], d[d.method == 'LD'].y.values
def match_one(k, Z, miss, nb=100):
    Y, y = matched(k, Z, miss); o = []
    for m in ('LD', 'MI', 'MLINGAM'): c, f = O.confidence(Y, m, [41, k], nb); o.append(pd.DataFrame(dict(graph=k, selfmask=k % 2, method=m, y=y, conf=c[0][I, J], fail=f)))
    return pd.concat(o)
def real_one(s, kw, m, r, nb): x, Z, aux = load_bd.load(**kw); c, f = O.confidence(Z, m, [43, r], nb, aux=aux); return s, m, c[0]*(nb-f), nb-f, len(Z), int((~np.isnan(Z).any(1)).sum()), f
if __name__ == '__main__':
    import official_app as W; stage = sys.argv[1]
    if stage == 'match':
        _, Z, _ = load_bd.load(); miss = np.isnan(Z).mean(0); d = pd.concat(Parallel(14)(delayed(W.match_one)(k, Z, miss) for k in range(int(sys.argv[2])))); d.to_pickle(f'{OUT}/matched_sim.pkl'); print('failed fits', int(d.groupby(['graph', 'method']).fail.first().sum()))
    if stage == 'real':
        S = {'main': {}, 'ratio_filtered': dict(drop_ratio=True), 'DMC+CMC': dict(sites=('DMC', 'CMC'))}; r = Parallel(14)(delayed(W.real_one)(k, kw, m, s, 50) for k, kw in S.items() for m in MM for s in range(10)); print('failed fits', sum(a[6] for a in r)); pd.to_pickle([a[:6] for a in r], f'{OUT}/bd_boot.pkl')
