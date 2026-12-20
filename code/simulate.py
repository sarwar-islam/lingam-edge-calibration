import os, sys, time
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import brentq
sys.path.insert(0, os.path.dirname(__file__))
import core
METHODS = ['FULL', 'LD', 'MI', 'MLINGAM', 'MLINGAM-O']
MECH = ['MCAR', 'MAR', 'MNAR', 'SELF']

def make(n, mech, rate, rng, p=6, deg=2.0, k=3):
    perm = rng.permutation(p); B = np.zeros((p, p))
    for a in range(p):
        for b in range(a):
            if rng.random() < deg/(p-1): B[perm[a], perm[b]] = rng.choice([-1, 1])*rng.uniform(.5, 1.5)
    X = np.linalg.solve(np.eye(p)-B, rng.laplace(size=(p, n))).T
    miss = rng.permutation(p)[:k]; obs = np.setdiff1d(np.arange(p), miss); Z = (X-X.mean(0))/X.std(0)
    Y = X.copy(); pobs = np.ones(n)
    for t, i in enumerate(miss):
        if mech == 'MCAR': eta = np.zeros(n)
        elif mech == 'SELF': eta = 2*Z[:, i]
        else:
            pa = rng.choice(obs if mech == 'MAR' else miss[miss != i], 2, replace=False)
            eta = Z[:, pa]@(rng.choice([-1, 1], 2)*1.5)
        c = brentq(lambda c: np.mean(1/(1+np.exp(-(eta+c))))-rate, -30, 30)
        q = 1/(1+np.exp(-(eta+c))); Y[rng.random(n) < q, i] = np.nan; pobs *= 1-q
    return B, X, Y, pobs

def one(n, mech, rate, rep, nb):
    rng = np.random.default_rng([n, MECH.index(mech), int(rate*100), rep])
    B, X, Y, pobs = make(n, mech, rate, rng); p = len(B); I, J = np.where(~np.eye(p, dtype=bool)); out = []
    for m in METHODS:
        c = core.confidence(Y, m, rng, nb, X, pobs)
        out.append(pd.DataFrame(dict(n=n, mech=mech, rate=rate, rep=rep, method=m, to=I, frm=J, y=(B[I, J] != 0).astype(int),
            adj=((B+B.T)[I, J] != 0).astype(int), conf=c[0][I, J], conf_thr=c[1][I, J], cc=np.mean(~np.isnan(Y).any(1)))))
    return pd.concat(out)

if __name__ == '__main__':
    reps, nb = int(sys.argv[1]), int(sys.argv[2]); ns = [int(v) for v in sys.argv[3].split(',')]; t = time.time()
    jobs = [(n, m, r, k, nb) for n in ns for m in MECH for r in (.15, .30) for k in range(reps)]
    d = pd.concat(Parallel(14)(delayed(one)(*j) for j in jobs))
    d.to_pickle(f'results/edges_{"_".join(map(str, ns))}_{reps}x{nb}.pkl'); print(len(jobs), 'datasets', round(time.time()-t), 's')
