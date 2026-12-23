"""Checks of the fourth extension with separate code. Usage: audit3_verify.py stats | steps | bias. Output: results/audit3/verify_*.csv
stats: the Q tests recomputed from the raw edge files. steps: minimal and corrected edge step rebuilt from scratch and compared edge by edge.
bias (exploratory): size of the error in the regression coefficients, true causal order, n = 100,000, for no weights, package weights and complete weights."""
import glob, os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
def rows_weights(D, m, need, full=True):
    par = m._missingness_mechanisms_parents; co = m._missingness_mechanisms_coef; todo = list(need); S = set()
    while todo:
        v = int(todo.pop())
        if v not in S: S.add(v); todo += [int(a) for a in par.get(v, [])]
    keep = np.isfinite(D[:, sorted(S)]).all(axis=1); R = D[keep]; lw = np.zeros(len(R))
    for v in (S if full else set(need)):
        if v in par: lw += np.logaddexp(0, co[v][0]+(R[:, list(par[v])]@np.asarray(co[v])[1:] if len(par[v]) else 0))     # -log P(observed)
    return R, np.exp(lw)
def rebuilt(D, m, second_weighted):
    from sklearn.linear_model import Lasso, lars_path_gram
    K = [int(v) for v in m.causal_order_]; p = len(K); E = np.zeros((p, p), bool)
    def path(X, y, ne):
        k = X.shape[1]; r = y-X@np.linalg.solve(X.T@X, X.T@y); s2 = r@r/(ne-k-1); al, _, C = lars_path_gram(X.T@y, X.T@X, n_samples=len(y), method='lasso'); crit = [np.sum((y-X@C[:, j])**2)/s2+np.log(ne)*np.sum(np.abs(C[:, j]) > 1e-15) for j in range(C.shape[1])]; return C[:, int(np.argmin(crit))]
    for q in range(1, p):
        t, pred = K[q], K[:q]
        while pred:
            R, w = rows_weights(D, m, [t]+pred); w = np.minimum(w, np.quantile(w, .99)) if second_weighted else w; Z = (R-R.mean(0))/R.std(0); u = w/w.sum(); s = np.sqrt(u*len(u)); X, y = Z[:, pred], Z[:, t]; Xc, yc = (X-u@X)*s[:, None], (y-u@y)*s
            a = np.abs(Lasso(alpha=.1, fit_intercept=False).fit(Xc, yc).coef_)
            if second_weighted: ne = 1/np.sum(u**2); g = np.sqrt(u*ne); b = path((X*a-u@(X*a))[:, a > 0]*g[:, None], (y-u@y)*g, ne) if (a > 0).any() else []
            else: V = (X*a)[:, a > 0]; b = path(V-V.mean(0), y-y.mean(), len(y)) if (a > 0).any() else []
            f = np.zeros(len(pred), bool); f[np.where(a > 0)[0]] = np.abs(b) > 1e-12
            if f.all(): break
            pred = [v for v, z in zip(pred, f) if z]
        E[t, pred] = True
    return E
def step(k):
    import audit3_sim as S3, audit_sim as A, lingam.missingness_lingam as ML; n = (200, 500, 1500, 5000)[k % 4]; mech = 'ABCD'[(k//4) % 4]; _, _, Y, _, _ = A.make('BASE', n, mech, .3, 5200+k); S3.S2.M.update(mode=None, cache=None); m = ML.mLiNGAM().fit(Y)
    return [k, n, mech, *(int((rebuilt(Y, m, v) != (S3.edge(Y, m, *S3.RUN[q]) != 0)).sum()) for q, v in (('P.min', False), ('P.cor', True)))]
def bias(k, n=100000):
    import audit_sim as A, core, lingam.missingness_lingam as ML; B, X, Y, _, perm = A.make('BASE', n, 'A', .3, 5300+k) if n <= A.NMAX else big(k, n); m = ML.mLiNGAM(); sub = Y[:20000]; m.fit(sub); perm = [int(v) for v in perm]; out = []
    for q in range(1, len(perm)):
        t, P = perm[q], perm[:q]
        for lab, full in (('package', False), ('complete', True), ('none', None)):
            R, w = rows_weights(Y, m, [t]+P, bool(full)); w = np.ones(len(R)) if full is None else np.minimum(w, np.quantile(w, .99)); u = w/w.sum(); Z = R[:, P]-u@R[:, P]; b = np.linalg.solve((Z*u[:, None]).T@Z, (Z*u[:, None]).T@(R[:, t]-u@R[:, t])); out += [(k, lab, t, v, B[t, v], x) for v, x in zip(P, b)]
    return out
def big(k, n):
    import audit_sim as A; old = A.NMAX; A.NMAX = n
    try: return A.make('BASE', n, 'A', .3, 5300+k)
    finally: A.NMAX = old
if __name__ == '__main__':
    import audit3_verify as V; O = 'results/audit3/'; J = int(os.environ.get('JOBS', 4))
    if sys.argv[1] == 'stats':
        from scipy.stats import wilcoxon; rng = np.random.default_rng(77); f = lambda *c: pd.read_pickle(O+'parts/'+'_'.join(map(str, c))+'.pkl'); L = lambda *c: f(*c).assign(s=lambda d: (d.conf-d.y)**2).pivot_table(index='rep', columns='method', values='s', aggfunc='mean'); a, b = L('BASE', 5000, 'A', .3), L('BASE', 1500, 'A', .3); R = []
        ci = lambda x: np.quantile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(10000)], [.025, .975])
        for h, x in (('Q1', a.P-a['P.min']), ('Q2', a.P-a['P.cor']), ('Q3', b.P-b['P.cor']), ('Q4', a.LD-a['P.cor'])): R.append([h, len(x), x.mean(), *ci(x.values), wilcoxon(x, alternative='greater').pvalue])
        for n, c in ((200, 'A'), (500, 'A'), (5000, 'B'), (5000, 'C'), (5000, 'D')): w = L('BASE', n, c, .3); x = w['P.cor']-w.P; R.append(['Q5'+c+str(n), len(x), x.mean(), *ci(x.values), np.nan])
        R = pd.DataFrame(R, columns=['H', 'N', 'mean', 'lo', 'hi', 'p']); t = pd.concat([pd.read_csv(O+'tests_Q.csv'), pd.read_csv(O+'noninferiority.csv')]); R['diff_mean'] = R['mean']-t['mean'].values; R['diff_hi'] = R.hi-t.hi.values; R['paper_p'] = list(t.p[:4])+[np.nan]*5; print(R.to_string()); R.to_csv(O+'verify_stats.csv', index=False)
        D = pd.concat([pd.read_pickle(g)[['design', 'n', 'mech', 'rep', 'method', 'fail']] for g in glob.glob(O+'parts/*.pkl')]); print('datasets', len(D.drop_duplicates(['design', 'n', 'mech', 'rep'])), 'failed fits', D.groupby(['design', 'n', 'mech', 'rep', 'method']).fail.first().sum())
    if sys.argv[1] == 'steps':
        R = pd.DataFrame(Parallel(J)(delayed(V.step)(k) for k in range(48)), columns=['k', 'n', 'mech', 'minimal', 'corrected']); R.to_csv(O+'verify_steps.csv', index=False); print('48 datasets, 30 pairs each; datasets with any different edge: minimal', (R.minimal > 0).sum(), 'corrected', (R.corrected > 0).sum()); print(R[(R.minimal > 0) | (R.corrected > 0)].to_string())
    if sys.argv[1] == 'bias':
        R = pd.DataFrame(sum(Parallel(J)(delayed(V.bias)(k) for k in range(40)), []), columns=['k', 'weights', 'to', 'frm', 'true', 'est']); R.to_csv(O+'verify_bias.csv', index=False); R['err'] = (R.est-R.true).abs(); g = R.groupby(['weights', 'k']); print(pd.DataFrame({'mean error': g.err.mean().groupby(level=0).mean(), 'no-edge pairs': R[R.true == 0].groupby(['weights', 'k']).err.mean().groupby(level=0).mean(), 'share of no-edge pairs above 0.05': (R[R.true == 0].err > .05).groupby(R.weights).mean()}).round(4).to_string())
