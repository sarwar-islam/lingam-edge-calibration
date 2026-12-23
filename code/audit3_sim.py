"""Fourth extension: why the package's edge step falls short, and a corrected edge step. Usage: audit3_sim.py test | dev N REPS NB | run.
Edge step = weights . rule.  Weights: '0' none; 'p' as in the package (indicators of target and predictors only); 'c' every indicator that the row selection conditions on.
Rules: 'L' package lasso (second stage unweighted); 'Lw' second stage weighted, effective n; 't' weighted regression with robust t and BIC-type threshold."""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit2_sim as S2, audit_sim as A, core, numpy as np, pandas as pd, lingam.missingness_lingam as ML
from joblib import Parallel, delayed
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Lasso, LassoLarsIC
def closure(v, pa):
    s = set(v)
    while True:
        t = s.union(*[pa.get(j, []) for j in s])
        if t == s: return sorted(s)
        s = t
def edge(X, m, wt, rule, cap=None):
    """Edges for the causal order and missingness model of a fitted package object m."""
    pa, co, K, p = m._missingness_mechanisms_parents, m._missingness_mechanisms_coef, m.causal_order_, X.shape[1]; B = np.zeros((p, p)); N = np.isnan(X)
    def data(v):
        s = closure(v, pa); D = X[~N[:, s].any(1)]; w = np.ones(len(D))
        for i in ([] if wt == '0' else v if wt == 'p' else s):
            if i in pa: w = w/(1-(m._logistic_prediction(D[:, pa[i]], co[i]) if len(pa[i]) else np.full(len(D), 1/(1+np.exp(-co[i][0])))))
        return D, np.minimum(w, np.quantile(w, cap)) if cap and len(w) else w
    for q in range(1, p):
        i, P = K[q], list(K[:q])
        if rule == 't':
            D, w = data([i]+P)
            if len(D) <= len(P)+2: raise ValueError('too few rows')
            w = w/w.sum(); D = D-w@D; Z = D[:, P]; Zw = Z*w[:, None]; V = np.linalg.pinv(Zw.T@Z); b = V@(Zw.T@D[:, i]); e = D[:, i]-Z@b; S = Zw*e[:, None]; t = b/np.sqrt(np.maximum(np.diag(V@(S.T@S)@V), 1e-300)); B[i, P] = np.abs(t) > np.sqrt(np.log(max(1/np.sum(w**2), 3))); continue
        while P:
            D, w = data([i]+P); Z = StandardScaler().fit_transform(D); c1 = np.abs(Lasso(alpha=.1).fit(Z[:, P], Z[:, i], sample_weight=w).coef_)
            if rule == 'Lw': S2.M.update(mode='ess', w=w); c2 = S2.Second().fit(Z[:, P]*c1, Z[:, i]).coef_; S2.M['mode'] = None
            else: c2 = LassoLarsIC(criterion='bic').fit(Z[:, P]*c1, Z[:, i]).coef_
            k = np.abs(c1*c2) > 0; Q = [a for a, z in zip(P, k) if z]
            if len(Q) == len(P): break
            P = Q
        B[i, P] = 1
    return B
DEV = {'p.L': ('p', 'L'), 'c.L': ('c', 'L'), 'p.Lw': ('p', 'Lw'), 'c.Lw': ('c', 'Lw'), '0.t': ('0', 't'), 'p.t': ('p', 't'), 'c.t': ('c', 't'), 'c.L-cap': ('c', 'L', .99), 'c.Lw-cap': ('c', 'Lw', .99), 'c.t-cap': ('c', 't', .99)}
def fits(D, names):
    S2.M.update(mode=None, cache=None); m = ML.mLiNGAM().fit(D); o = {'P': m.adjacency_matrix_ != 0}
    for k in names:
        try: o[k] = edge(D, m, *DEV[k])
        except Exception: pass
    if 'ours' in names or names is DEV:
        C = D[~np.isnan(D).any(1)]
        if len(C) > 3*D.shape[1]: o['ours.t'] = A.fit_t(C, core.est_weights(D), m.causal_order_)
    return o
def devjob(mech, n, rep, nb):
    import audit3_sim as S3; B, X, Y, _, _ = A.make('BASE', n, mech, .3, rep); r = np.random.default_rng([101, n, rep]); p = 6; S = {}; ok = {}
    for _ in range(nb):
        for k, b in S3.fits(Y[r.integers(0, n, n)], S3.DEV).items(): S[k] = S.get(k, 0)+b; ok[k] = ok.get(k, 0)+1
    I, J = np.where(~np.eye(p, dtype=bool)); return pd.concat([pd.DataFrame(dict(mech=mech, n=n, rep=rep, method=k, y=(B[I, J] != 0)*1, conf=(S[k]/ok[k])[I, J], fail=nb-ok[k])) for k in S])
if __name__ == '__main__':
    import audit3_sim as S3, ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    if sys.argv[1] == 'test':
        bad = 0
        for k in range(24):
            n = (200, 500, 1500)[k % 3]; B, X, Y, _, _ = A.make('BASE', n, 'ABCD'[k % 4], .3, 5000+k)
            S2.M.update(mode=None, cache=None); m = ML.mLiNGAM().fit(Y); bad += not np.array_equal(S3.edge(Y, m, 'p', 'L') != 0, m.adjacency_matrix_ != 0)
        print('24 datasets: rebuilt package edge step differs from the package in', bad)
    if sys.argv[1] == 'dev':
        n, reps, nb = map(int, sys.argv[2:5]); t = time.time(); d = pd.concat(Parallel(14)(delayed(S3.devjob)(m, n, r, nb) for m in 'ABCD' for r in range(5100, 5100+reps))); os.makedirs('results/audit3', exist_ok=True); d.to_pickle(f'results/audit3/dev_{n}.pkl')
        d['b'] = (d.conf-d.y)**2; w = d.groupby(['mech', 'rep', 'method']).b.mean().unstack(); print(n, 'min', round((time.time()-t)/60, 1), 'fails', d[d.fail > 0].groupby('method').fail.max().to_dict()); print(w.groupby(level=0).mean().round(4).T.to_string()); s = d[d.conf >= .5]; print('gap'); print((s.conf-s.y).groupby([s.method, s.mech]).mean().unstack().round(3).to_string())
# ---- confirmatory run (Amendment 6)
RUN = {'P.min': ('c', 'L'), 'P.cor': ('c', 'Lw', .99)}; ALL = ['FULL', 'LD', 'MI', 'P', 'P.min', 'P.cor', 'T.cor', 'ours.t']
def job(design, n, mech, rate, rep, nb=100):
    import official as O
    if design == 'BASE': B, X, Y, _, perm = A.make('BASE', n, mech, rate, rep)
    else:
        B, X, Y = S2.hard(design, n, rep, **S2.HARD[design]); left = list(range(len(B))); perm = []
        while left: i = next(i for i in left if not B[i, left].any()); perm.append(i); left.remove(i)
    p = len(B); sd = [103, ['BASE', *S2.HARD].index(design), n, ['A', 'B', 'C', 'D', 'mixed'].index(mech), rep]; r = np.random.default_rng([*sd, 1]); im = np.random.default_rng([*sd, 2]); S = {k: np.zeros((p, p)) for k in ALL}; ok = dict.fromkeys(ALL, 0)
    def add(k, f):
        try: b = np.asarray(f(), float)
        except Exception: return
        if np.isfinite(b).all(): S[k] += b != 0; ok[k] += 1
    class V: pass
    for _ in range(nb):
        ix = r.integers(0, n, n); D = Y[ix]; C = D[~np.isnan(D).any(1)]; S2.M.update(mode=None, cache=None)
        add('FULL', lambda: O.est(X[ix])); add('LD', lambda: O.est(C)); add('MI', lambda: O.est(core.impute(D, im)))
        try: m = ML.mLiNGAM().fit(D)
        except Exception: continue
        add('P', lambda: m.adjacency_matrix_)
        for k in RUN: add(k, lambda: edge(D, m, *RUN[k]))
        t = V(); t._missingness_mechanisms_parents, t._missingness_mechanisms_coef, t._logistic_prediction, t.causal_order_ = m._missingness_mechanisms_parents, m._missingness_mechanisms_coef, m._logistic_prediction, [int(i) for i in perm]; add('T.cor', lambda: edge(D, t, 'c', 'Lw', .99))
        add('ours.t', lambda: A.fit_t(C, core.est_weights(D), [int(v) for v in m.causal_order_]))
    return S2.frame(B, S, ok, nb, Y, design=design, n=n, mech=mech, rate=rate, rep=rep)
CELLS = [('BASE', 5000, 'A', .3), ('BASE', 1500, 'A', .3), ('BASE', 200, 'A', .3), ('BASE', 500, 'A', .3), ('BASE', 5000, 'B', .3), ('BASE', 5000, 'C', .3), ('BASE', 5000, 'D', .3), ('K5', 1500, 'A', .3), ('MIXED', 1500, 'mixed', .3), ('COMBO', 1500, 'D', .4), ('BASE', 500, 'B', .3), ('BASE', 500, 'C', .3), ('BASE', 500, 'D', .3)]
REPS = lambda c: range(2000, 2100 if c[0] != 'BASE' or c[2] != 'A' and c[1] == 500 else 2150)
if __name__ == '__main__' and sys.argv[1] in ('time', 'run'):
    OUT = 'results/audit3/parts'; os.makedirs(OUT, exist_ok=True); t0 = time.time()
    if sys.argv[1] == 'time':
        def f(c): import audit3_sim as S3; t = time.perf_counter(); d = S3.job(*c, 5999, 3); return time.perf_counter()-t, d.groupby('method').fail.first().sum(), S3.edge(*(lambda q: (q[2], ML.mLiNGAM().fit(q[2])))(A.make('BASE', 500, 'A', .3, 5998)), 'c', 'L').sum() > 0
        tot = 0
        for c, (s, k, _) in zip(CELLS, Parallel(13)(delayed(f)(c) for c in CELLS)): h = s/3*100*len(REPS(c))/14/60; tot += h; print(*c, round(h, 1), 'min fails', k)
        print('total', round(tot), 'min')
    else:
        with Parallel(14) as Pl:
            for c in CELLS:
                g = f'{OUT}/'+'_'.join(map(str, c))+'.pkl'; t = time.time()
                if not os.path.exists(g): pd.concat(Pl(delayed(S3.job)(*c, r) for r in REPS(c))).to_pickle(g+'.tmp'); os.replace(g+'.tmp', g)
                q = pd.read_pickle(g).groupby(['rep', 'method']).fail.first().groupby('method').sum(); print(os.path.basename(g), round(time.time()-t), 's fails', q[q > 0].to_dict(), 'elapsed', round((time.time()-t0)/60), flush=True)
        print('done')
