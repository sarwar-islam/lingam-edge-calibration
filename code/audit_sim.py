"""Amendment 4 simulations (audit). Usage: audit_sim.py run | time | check. One checkpoint per cell in results/audit/parts; resumable.
Graphs, disturbances and bootstrap rows are shared by all mechanisms, rates and methods of one design; smaller n are the first rows of larger n.
Missingness (logit SD about 2.1 in every mechanism; intercept set to reach the rate; three variables incomplete):
  A   each gap depends on the other two incomplete variables (formula of the main study, 'MNAR')
  B   each gap depends on the variable itself ('SELF' of the main study, slope 2)
  C   all gaps depend on one unrecorded variable U, a noisy EFFECT of two incomplete variables (like 'looks ill'); U is not a confounder
  D   each gap depends on the variable itself and on one other incomplete variable"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import official as O, numpy as np, pandas as pd, core, lingam.missingness_lingam as ML
from joblib import Parallel, delayed
from scipy.optimize import brentq
DES = {'BASE': {}, 'GAUSS': dict(noise='gauss'), 'T5': dict(noise='t5'), 'DENSE': dict(deg=3.5), 'P20': dict(p=20)}
NMAX = 5000
def make(design, n, mech, rate, rep, p=6, deg=2., k=3, noise='laplace'):
    r = np.random.default_rng([71, list(DES).index(design), rep]); perm = r.permutation(p); B = np.zeros((p, p))
    for a in range(p):
        for b in range(a):
            if r.random() < deg/(p-1): B[perm[a], perm[b]] = r.choice([-1, 1])*r.uniform(.5, 1.5)
    s2 = np.sqrt(2); E = {'laplace': lambda: r.laplace(size=(NMAX, p)), 'gauss': lambda: r.normal(size=(NMAX, p))*s2, 't5': lambda: r.standard_t(5, (NMAX, p))*np.sqrt(2*3/5)}[noise]()
    X = np.linalg.solve(np.eye(p)-B, E[:n].T).T; miss = r.permutation(p)[:k]; sg = r.choice([-1, 1], (k, 3)); two = r.choice(k, 2, replace=False); su = r.choice([-1, 1], 2); oth = r.integers(1, k, k)
    eu = r.normal(size=NMAX)[:n]; V = r.random((NMAX, k))[:n]; Z = (X-X.mean(0))/X.std(0); Y = X.copy()
    U = Z[:, miss[two]]@su; U = (U/U.std()+.5*eu)/np.sqrt(1.25)
    for t, i in enumerate(miss):
        o = [miss[(t+1) % k], miss[(t+2) % k]]
        eta = {'A': lambda: 1.5*Z[:, o]@sg[t, :2], 'B': lambda: 2*Z[:, i], 'C': lambda: 2.1*U*sg[t, 2], 'D': lambda: 1.5*Z[:, i]*sg[t, 0]+1.5*Z[:, miss[(t+oth[t]) % k]]*sg[t, 1]}[mech]()
        c = brentq(lambda c: np.mean(1/(1+np.exp(-(eta+c))))-rate, -60, 60); Y[V[:, t] < 1/(1+np.exp(-(eta+c))), i] = np.nan
    return B, X, Y, U, perm
class Given(ML.mLiNGAM):
    """The package estimator with the causal order supplied; every other step unchanged."""
    def setk(self, K): self._g = list(K); return self
    def _search_causal_order_top_down(self, X, U): return self._g[len(self._g)-len(U)]
def fit_t(X, w, K):
    """Our edge step (core.fit) for a supplied order: weighted regression on complete rows, robust t."""
    n, p = X.shape; w = np.full(n, 1/n) if w is None else w/w.sum(); X = X-w@X; B = np.zeros((p, p)); T = B.copy()
    for q in range(1, p):
        P = K[:q]; i = K[q]; A = X[:, P]; Aw = A*w[:, None]; M = np.linalg.pinv(Aw.T@A); b = M@(Aw.T@X[:, i]); e = X[:, i]-A@b; S = Aw*e[:, None]; B[i, P] = b; T[i, P] = b/np.sqrt(np.maximum(np.diag(M@(S.T@S)@M), 1e-300))
    return core.select((B, T, 1/np.sum(w**2)))[0].astype(float)
STD = ['FULL', 'LD', 'MI', 'MLINGAM']
# order source . edge step.  orders: P package (pairwise rows, unweighted), U complete rows unweighted, W complete rows weighted, T true order
ABL = ['P.P', 'U.P', 'W.P', 'T.P', 'P.T', 'U.T', 'W.T', 'W.T-nocap', 'T.T', 'LD.T', 'MI.T', 'LD-half', 'MI-half', 'ML-half']
def boot(X, Y, U, perm, what, seed, nb):
    n, p = Y.shape; names = STD+(['MI+U'] if U is not None else []) if what == 'std' else ABL; S = {m: np.zeros((2, p, p)) for m in names}; ok = dict.fromkeys(names, 0)
    ib = np.random.default_rng([*seed, 1]); im = np.random.default_rng([*seed, 2]); ih = np.random.default_rng([*seed, 4]); np.random.seed(int(np.random.default_rng([*seed, 3]).integers(2**31)))
    def add(m, f):
        try: b = np.asarray(f(), float)
        except Exception: return
        if np.isfinite(b).all(): S[m] += np.array([b != 0, np.abs(b) > .1]); ok[m] += 1
    for _ in range(nb):
        ix = ib.integers(0, n, n); D = Y[ix]; cc = ~np.isnan(D).any(1)
        if what == 'std':
            add('FULL', lambda: O.est(X[ix])); add('LD', lambda: O.est(D[cc])); add('MI', lambda: O.est(core.impute(D, im))); add('MLINGAM', lambda: O.est(D))
            if U is not None: add('MI+U', lambda: O.est(core.impute(np.c_[D, U[ix]], im)[:, :p]))
            continue
        C = D[cc]; h = {}
        def pk(): m = ML.mLiNGAM().fit(D); h['P'] = [int(v) for v in m.causal_order_]; return m.adjacency_matrix_
        add('P.P', pk)
        if len(C) > 3*p:
            w = core.est_weights(D, 1.); wc = np.minimum(w, np.quantile(w, .99)); h['U'] = core.order(C, np.full(len(C), 1/len(C))); h['W'] = core.order(C, wc/wc.sum()); h['T'] = list(perm)
            for k in 'UWT': add(k+'.P', lambda: Given().setk(h[k]).fit(D).adjacency_matrix_)
            for k in 'PUWT':
                if k in h: add(k+'.T', lambda: fit_t(C, wc, h[k]))
            add('W.T-nocap', lambda: fit_t(C, w, core.order(C, w/w.sum()))); add('LD.T', lambda: fit_t(C, None, h['U']))
        I = core.impute(D, im); add('MI.T', lambda: fit_t(I, None, core.order(I, np.full(n, 1/n))))
        ix = ih.permutation(n)[:n//2]; D = Y[ix]; add('LD-half', lambda: O.est(D[~np.isnan(D).any(1)])); add('MI-half', lambda: O.est(core.impute(D, im))); add('ML-half', lambda: O.est(D))
    return {m: (S[m]/max(ok[m], 1), nb-ok[m]) for m in names}
def run(what, design, n, mech, rate, rep, nb=100):
    B, X, Y, U, perm = make(design, n, mech, rate, rep, **DES[design]); p = len(B); I, J = np.where(~np.eye(p, dtype=bool))
    R = boot(X, Y, U if mech == 'C' else None, perm, what, [73, list(DES).index(design), n, 'ABCD'.index(mech), int(rate*100), rep], nb)
    return pd.concat([pd.DataFrame(dict(design=design, n=n, mech=mech, rate=rate, rep=rep, method=m, to=I, frm=J, y=(B[I, J] != 0).astype(int), conf=c[0][I, J], conf_thr=c[1][I, J], cc=np.mean(~np.isnan(Y).any(1)), fail=f)) for m, (c, f) in R.items()])
C1 = [('std', 'BASE', n, m, .3) for n in (500, 1500, 5000) for m in 'ABCD']; C2 = [('abl', 'BASE', n, 'A', .3) for n in (500, 1500, 5000)]
C3 = [('std', 'BASE', 1500, m, r) for r in (.1, .5, .7) for m in 'ABCD']; C4 = [('std', d, 1500, 'A', .3) for d in ('GAUSS', 'T5', 'DENSE', 'P20')]
CELLS = C1[:4]+C2[:1]+C1[4:]+C2[1:]+C3+C4; REPS = lambda c: 200 if c in C1 else 50 if c[1] == 'P20' else 100
if __name__ == '__main__':
    import audit_sim as A, ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000); OUT = 'results/audit/parts'; os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == 'time':
        def f(c): import audit_sim as A; t = time.perf_counter(); d = A.run(*c, 99999, 3); return (time.perf_counter()-t)/3*100, d.groupby('method').fail.first().to_dict()
        R = Parallel(14)(delayed(f)(c) for c in CELLS); tot = 0
        for c, (s, fl) in zip(CELLS, R): tot += s*REPS(c)/14/3600; print(*c, 'sec per dataset', round(s), 'cell min', round(s*REPS(c)/14/60, 1), {k: v for k, v in fl.items() if v})
        print('total hours', round(tot, 1)); sys.exit()
    t0 = time.time()
    with Parallel(14) as P:
        for c in CELLS:
            f = f'{OUT}/'+'_'.join(map(str, c))+'.pkl'; t = time.time()
            if not os.path.exists(f): pd.concat(P(delayed(A.run)(*c, r) for r in range(REPS(c)))).to_pickle(f+'.tmp'); os.replace(f+'.tmp', f)
            q = pd.read_pickle(f).groupby(['rep', 'method']).fail.first().groupby('method').sum(); print(os.path.basename(f), round(time.time()-t), 's fails', q[q > 0].to_dict(), 'elapsed', round((time.time()-t0)/60), 'min', flush=True)
    print('done')
