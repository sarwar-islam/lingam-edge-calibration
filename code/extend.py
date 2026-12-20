"""Amendment 2 simulations. Usage: extend.py run | extend.py time. One checkpoint per cell; resumable."""
import os, sys, time
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, core
from joblib import Parallel, delayed
from scipy.optimize import brentq
from scipy.stats import gennorm
SC = {'BASE': {}, 'P12': dict(p=12), 'WEAK': dict(shape=1.5), 'CONF': dict(conf=True)}; METHODS = ['FULL', 'LD', 'MI', 'MLINGAM']
def make(n, mech, rate, rng, p=6, deg=2., k=3, shape=1., conf=False):
    perm = rng.permutation(p); B = np.zeros((p, p))
    for a in range(p):
        for b in range(a):
            if rng.random() < deg/(p-1): B[perm[a], perm[b]] = rng.choice([-1, 1])*rng.uniform(.5, 1.5)
    E = gennorm.rvs(shape, size=(p, n), random_state=rng)
    E = E/gennorm.std(shape)*np.sqrt(2)                              # same variance as the Laplace noise of the main study
    if conf:
        u = rng.laplace(size=n); i = rng.choice(p, 2, replace=False); E[i] += (rng.choice([-1, 1], 2)*rng.uniform(.5, 1., 2))[:, None]*u
    X = np.linalg.solve(np.eye(p)-B, E).T; miss = rng.permutation(p)[:k]; obs = np.setdiff1d(np.arange(p), miss); Z = (X-X.mean(0))/X.std(0); Y = X.copy()
    for i in miss:
        pa = rng.choice(obs if mech == 'MAR' else miss[miss != i], 2, replace=False); eta = Z[:, pa]@(rng.choice([-1, 1], 2)*1.5)
        c = brentq(lambda c: np.mean(1/(1+np.exp(-(eta+c))))-rate, -30, 30); Y[rng.random(n) < 1/(1+np.exp(-(eta+c))), i] = np.nan
    return B, X, Y
def one(part, sc, n, mech, rate, rep, nb=100):
    rng = np.random.default_rng([99, list(SC).index(sc), n, mech == 'MAR', int(rate*100), rep]); B, X, Y = make(n, mech, rate, rng, **SC[sc]); p = len(B); I, J = np.where(~np.eye(p, dtype=bool)); o = []
    for m in METHODS: o.append(pd.DataFrame(dict(part=part, scenario=sc, n=n, mech=mech, rate=rate, rep=rep, method=m, y=(B[I, J] != 0).astype(int), conf=core.confidence(Y, m, rng, nb, X)[0][I, J], cc=np.mean(~np.isnan(Y).any(1)))))
    return pd.concat(o)
CELLS = [('A', s, n, 'MNAR', .30) for n in (500, 1500, 5000) for s in SC]+[('B', 'BASE', n, m, .22) for n in (800, 3000, 10000) for m in ('MAR', 'MNAR')]
if __name__ == '__main__':
    if sys.argv[1] == 'time':
        for c in CELLS: t = time.perf_counter(); d = one(*c, 100000, nb=4); print(c, d.shape[0], 'rows', round((time.perf_counter()-t)*25, 1), 's per dataset at B=100', flush=True)
        sys.exit()
    os.makedirs('results/ext', exist_ok=True)
    with Parallel(14) as P:
        for c in CELLS:
            f = 'results/ext/'+'_'.join(map(str, c))+'.pkl'; t = time.time()
            if not os.path.exists(f): pd.concat(P(delayed(one)(*c, r) for r in range(100))).to_pickle(f+'.tmp'); os.replace(f+'.tmp', f)
            print(f, round(time.time()-t), 's', flush=True)
    print('done')
