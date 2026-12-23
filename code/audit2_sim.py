"""Amendment 5 simulations. Usage: audit2_sim.py test | time | run. One checkpoint per cell in results/audit2/parts; resumable. Graph numbers start at 1000 (never used before)."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import official as O, audit_sim as A, core, numpy as np, pandas as pd, lingam.missingness_lingam as ML
from joblib import Parallel, delayed
from scipy.optimize import brentq
from scipy.stats import gennorm
from sklearn.linear_model import lars_path
L0, I0, B0 = ML.Lasso, ML.LassoLarsIC, ML.bic_select_logistic_l1
M = {'mode': None, 'w': None, 'cache': None, 'k': 0}      # state read by the wrappers below; mode None = package unchanged
class Lasso1(L0):
    """First lasso of the package; remembers the weights it receives (or drops them in mode P0)."""
    def fit(s, X, y, sample_weight=None, **k): M['w'] = sample_weight; return super().fit(X, y, sample_weight=None if M['mode'] == '0' else sample_weight, **k)
class Second:
    """Second lasso of the package (BIC along the LARS path), with observation weights. With equal weights it selects the same edges as LassoLarsIC (checked in 'test')."""
    def __init__(s, criterion='bic'): s.p = I0(criterion=criterion)
    def fit(s, X, y):
        w = M['w']
        if M['mode'] in (None, '0') or w is None or np.ndim(w) == 0: s.coef_ = s.p.fit(X, y).coef_; return s
        w = np.asarray(w, float); w = np.minimum(w, np.quantile(w, .99)) if M['mode'] == 'cap' else w; q = w/w.sum(); n, k = X.shape; ne = n if M['mode'] == 'n' else 1/np.sum(q**2)
        if ne <= k+1: s.coef_ = s.p.fit(X, y).coef_; return s
        r = np.sqrt(q*ne); X = (X-q@X)*r[:, None]; y = (y-q@y)*r; b = np.linalg.lstsq(X, y, rcond=None)[0]; s2 = np.sum((y-X@b)**2)/(ne-k-1)
        _, _, c = lars_path(X, y, method='lasso', eps=np.finfo(float).eps); rss = np.sum((y[:, None]-X@c)**2, 0); df = (np.abs(c) > np.finfo(float).eps).sum(0); s.coef_ = c[:, np.argmin(rss/s2+np.log(ne)*df)]; return s
def bic1(*a, **k):      # the missingness model does not depend on the variant: reuse it within one bootstrap sample
    c = M['cache']
    if c is None: return B0(*a, **k)
    M['k'] += 1
    if M['k'] > len(c): c.append(B0(*a, **k))
    return c[M['k']-1]
ML.Lasso, ML.LassoLarsIC, ML.bic_select_logistic_l1 = Lasso1, Second, bic1
ABL = ['P.P', 'P.P0', 'P.Pw', 'P.Pw-n', 'P.Pw-cap', 'W.Pw', 'P.T', 'P.T0', 'P.Tc']
def fit_tc(X, w, K):
    """Our weighted edge step with classical standard errors (effective sample size) in place of the robust ones."""
    n, p = X.shape; w = w/w.sum(); ne = 1/np.sum(w**2); X = X-w@X; B = np.zeros((p, p)); T = B.copy()
    for q in range(1, p):
        P = K[:q]; i = K[q]; D = X[:, P]; V = np.linalg.pinv((D*w[:, None]).T@D); b = V@((D*w[:, None]).T@X[:, i]); e = X[:, i]-D@b; s2 = w@e**2*ne/(ne-q-1); B[i, P] = b; T[i, P] = b/np.sqrt(np.maximum(np.diag(V)*s2/ne, 1e-300))
    return core.select((B, T, ne))[0].astype(float)
def fits(D):
    """All component variants on one bootstrap sample."""
    out = {}; M.update(cache=[], mode=None, k=0)
    def pk(mode, K=None): M.update(mode=mode, k=0); m = (ML.mLiNGAM() if K is None else A.Given().setk(K)).fit(D); M['mode'] = None; return m
    def add(k, f):
        try: out[k] = np.asarray(f(), float)
        except Exception: M['mode'] = None
    try: m = pk(None)
    except Exception: M['cache'] = None; return out
    out['P.P'] = m.adjacency_matrix_; K = [int(v) for v in m.causal_order_]
    for k, md in (('P.P0', '0'), ('P.Pw', 'ess'), ('P.Pw-n', 'n'), ('P.Pw-cap', 'cap')): add(k, lambda: pk(md, K).adjacency_matrix_)
    C = D[~np.isnan(D).any(1)]
    if len(C) > 3*D.shape[1]:
        w = core.est_weights(D); KW = core.order(C, w/w.sum()); add('W.Pw', lambda: pk('ess', KW).adjacency_matrix_); add('P.T', lambda: A.fit_t(C, w, K)); add('P.T0', lambda: A.fit_t(C, None, K)); add('P.Tc', lambda: fit_tc(C, w, K))
    M['cache'] = None; return out
HARD = {'WEAKC': dict(lo=.1, hi=.5), 'NONLIN': dict(f=np.tanh), 'K5': dict(k=5), 'MIXED': dict(mech='mixed'), 'COMBO': dict(p=10, lo=.3, hi=1., shape=1.5, conf=True, mech='D', rate=.4)}
def hard(name, n, rep, p=6, k=3, lo=.5, hi=1.5, f=None, mech='A', shape=1., conf=False, rate=.3):
    r = np.random.default_rng([81, list(HARD).index(name), rep]); perm = r.permutation(p); B = np.zeros((p, p))
    for a in range(p):
        for b in range(a):
            if r.random() < 2/(p-1): B[perm[a], perm[b]] = r.choice([-1, 1])*r.uniform(lo, hi)
    E = gennorm.rvs(shape, size=(n, p), random_state=r)/gennorm.std(shape)*np.sqrt(2)
    if conf: i = r.choice(p, 2, replace=False); E[:, i] += r.laplace(size=n)[:, None]*(r.choice([-1, 1], 2)*r.uniform(.5, 1., 2))
    X = np.zeros((n, p))
    for i in perm: X[:, i] = (X if f is None else f(X))@B[i]+E[:, i]
    miss = r.permutation(p)[:k]; obs = np.setdiff1d(np.arange(p), miss); Z = (X-X.mean(0))/X.std(0); Y = X.copy()
    for t, i in enumerate(miss):
        s = r.choice([-1, 1], 2); o = [miss[(t+1) % k], miss[(t+2) % k]]; m = mech if mech != 'mixed' else r.choice(['mcar', 'self', 'A', 'obs'])
        eta = {'A': lambda: 1.5*Z[:, o]@s, 'D': lambda: 1.5*Z[:, [i, o[0]]]@s, 'self': lambda: 2*Z[:, i], 'mcar': lambda: np.zeros(n), 'obs': lambda: 1.5*Z[:, r.choice(obs, 2, replace=False)]@s}[m]()
        c = brentq(lambda c: np.mean(1/(1+np.exp(-(eta+c))))-rate, -60, 60); Y[r.random(n) < 1/(1+np.exp(-(eta+c))), i] = np.nan
    return B, X, Y
def frame(B, S, ok, nb, Y, **k):
    p = len(B); I, J = np.where(~np.eye(p, dtype=bool)); return pd.concat([pd.DataFrame(dict(**k, method=m, to=I, frm=J, y=(B[I, J] != 0).astype(int), conf=(S[m]/max(ok[m], 1))[I, J], cc=np.mean(~np.isnan(Y).any(1)), fail=nb-ok[m])) for m in S])
def run(what, design, n, mech, rate, rep, nb=100):
    if what == 'std': return A.run('std', 'BASE', n, mech, rate, rep, nb)
    if what == 'boots': return pd.concat([frame(B, *count(Y, X, [91, s, rep], nb), nb, Y, design='BASE', n=n, mech=mech, rate=rate, rep=rep, set=s) for s in range(5) for B, X, Y, _, _ in [A.make('BASE', n, mech, rate, rep)]])
    if what == 'hard': B, X, Y = hard(design, n, rep, **HARD[design]); return frame(B, *count(Y, X, [83, list(HARD).index(design), rep], nb), nb, Y, design=design, n=n, mech=mech, rate=rate, rep=rep)
    B, X, Y, U, perm = A.make('BASE', n, mech, rate, rep); p = len(B); seed = [73, 0, n, 'ABCD'.index(mech), int(rate*100), rep]; ib = np.random.default_rng([*seed, 1]); S = {m: np.zeros((p, p)) for m in ABL}; ok = dict.fromkeys(ABL, 0)
    for _ in range(nb):
        for k, b in fits(Y[ib.integers(0, n, n)]).items():
            if np.isfinite(b).all(): S[k] += b != 0; ok[k] += 1
    return frame(B, S, ok, nb, Y, design='BASE', n=n, mech=mech, rate=rate, rep=rep)
def count(Y, X, seed, nb):
    S, ok = {}, {}
    for m in A.STD: c, f = O.confidence(Y, m, seed, nb, X); S[m] = c[0]*(nb-f); ok[m] = nb-f
    return S, ok
CELLS = [('abl', 'BASE', 5000, 'A', .3), ('std', 'BASE', 5000, 'A', .3), ('std', 'BASE', 200, 'A', .3), ('std', 'BASE', 500, 'A', .3), ('abl', 'BASE', 500, 'A', .3), ('hard', 'WEAKC', 1500, 'A', .3), ('hard', 'NONLIN', 1500, 'A', .3), ('hard', 'K5', 1500, 'A', .3), ('hard', 'MIXED', 1500, 'mixed', .3), ('hard', 'COMBO', 1500, 'D', .4), ('std', 'BASE', 500, 'B', .3), ('std', 'BASE', 500, 'C', .3), ('std', 'BASE', 500, 'D', .3), ('std', 'BASE', 5000, 'C', .3), ('std', 'BASE', 5000, 'D', .3), ('std', 'BASE', 5000, 'B', .3), ('abl', 'BASE', 1500, 'A', .3), ('boots', 'BASE', 1500, 'A', .3)]
REPS = lambda c: range(1000, 1040 if c[0] == 'boots' else 1100)
if __name__ == '__main__':
    import audit2_sim as S2, ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000); OUT = 'results/audit2/parts'; os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == 'test':
        bad = [0, 0, 0]; r = np.random.default_rng(5); N = 0
        for k in range(24):      # development graphs 5000+, not used in the study
            n = (200, 500, 1500)[k % 3]; B, X, Y, _, _ = A.make('BASE', n, 'ABCD'[k % 4], .3, 5000+k); D = Y[r.integers(0, n, n)]
            S2.M.update(mode=None, cache=None); a = ML.mLiNGAM().fit(D).adjacency_matrix_; S2.M['mode'] = None; f = S2.fits(D); bad[0] += not np.allclose(f['P.P'], a)
            Z = (X-X.mean(0))/X.std(0); t = Z[:, 0]; Q = Z[:, 1:]*r.uniform(.2, 1, 5); p0 = I0(criterion='bic').fit(Q, t).coef_ != 0; S2.M.update(mode='n', w=np.full(n, 2.)); bad[1] += (S2.Second().fit(Q, t).coef_ != 0).tolist() != p0.tolist(); S2.M['mode'] = None
            ML.Lasso, ML.LassoLarsIC, ML.bic_select_logistic_l1 = L0, I0, B0; bad[2] += not np.allclose(ML.mLiNGAM().fit(D).adjacency_matrix_, a); ML.Lasso, ML.LassoLarsIC, ML.bic_select_logistic_l1 = S2.Lasso1, S2.Second, S2.bic1; N += 1
        print('checks', N, '| cached fit differs:', bad[0], '| equal weights differ from LassoLarsIC:', bad[1], '| wrapped package differs from original:', bad[2]); sys.exit()
    if sys.argv[1] == 'time':
        def f(c): import audit2_sim as S2; t = time.perf_counter(); d = S2.run(*c, 5999, 2); return (time.perf_counter()-t)/2*100*(5 if c[0] == 'boots' else 1), int(d.groupby('method').fail.first().sum())
        R = Parallel(14)(delayed(f)(c) for c in CELLS); tot = 0
        for c, (s, fl) in zip(CELLS, R): h = s*len(REPS(c))/14/60; tot += h; print(*c, 'cell min', round(h, 1), 'fails', fl)
        print('total min', round(tot)); sys.exit()
    t0 = time.time()
    with Parallel(14) as P:
        for c in CELLS:
            f = f'{OUT}/'+'_'.join(map(str, c))+'.pkl'; t = time.time()
            if not os.path.exists(f): pd.concat(P(delayed(S2.run)(*c, r) for r in REPS(c))).to_pickle(f+'.tmp'); os.replace(f+'.tmp', f)
            q = pd.read_pickle(f).groupby(['rep', 'method']).fail.first().groupby('method').sum(); print(os.path.basename(f), round(time.time()-t), 's fails', q[q > 0].to_dict(), 'elapsed', round((time.time()-t0)/60), 'min', flush=True)
    print('done')
