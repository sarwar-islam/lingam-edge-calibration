"""Amendment 3: every method run through the published estimator (lingam 1.13.0, class mLiNGAM, defaults), so that only the
handling of missing data differs. Datasets are identical to the main study and Amendment 2 (same seeds).
Usage: official.py sim | match | real | time.  One checkpoint per cell; resumable.
FULL: mLiNGAM on data before deletion. LD: on complete rows. MI: on one stochastic imputation per bootstrap sample.
MLINGAM: on the incomplete data. An edge is selected when its coefficient survives the package's own adaptive-lasso pruning."""
import os, sys, time, warnings
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[v] = '1'
os.environ['PYTHONWARNINGS'] = 'ignore'; warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, core, simulate as S, extend as X2
import sklearn, lingam.utils as LU, lingam.missingness_lingam as ML
from joblib import Parallel, delayed
# Compatibility with scikit-learn 1.10 only (no change to the algorithm): the private path function returns one extra item and rejects boolean y.
if not hasattr(LU, '_path0'):
    LU._path0 = LU._logistic_regression_path
    def _path(X, y, **k): r = LU._path0(X, np.asarray(y, dtype=float), **k); return (r[0], r[2], r[3]) if len(r) == 4 else r
    LU._logistic_regression_path = _path
METHODS = ['FULL', 'LD', 'MI', 'MLINGAM']
sklearn.set_config(assume_finite=True, skip_parameter_validation=True)   # skips input checks only
class Fast(ML.mLiNGAM):
    """Complete data only: the same ordering criterion, vectorised (core.order). test_official.py checks that results are identical."""
    def _search_causal_order_top_down(self, X, U):
        if len(U) == X.shape[1]: self._o = core.order(X, np.full(len(X), 1/len(X)))
        return self._o[X.shape[1]-len(U)]
def est(D): return (ML.mLiNGAM if np.isnan(D).any() else Fast)().fit(D).adjacency_matrix_
def confidence(Y, m, seed, nb, full=None, aux=None):
    """Edge frequencies under (package pruning, |b|>0.1) and the number of failed fits. Bootstrap rows are shared by all methods."""
    n, p = Y.shape; a = np.zeros((2, p, p)); ok = 0; ib = np.random.default_rng([*seed, 1]); im = np.random.default_rng([*seed, 2]); np.random.seed(int(np.random.default_rng([*seed, 3]).integers(2**31)))
    for _ in range(nb):
        ix = ib.integers(0, n, n); D = Y[ix]
        try:
            if m == 'FULL': b = est(full[ix])
            elif m == 'LD': b = est(D[~np.isnan(D).any(1)])
            elif m == 'MI': b = est(core.impute(D, im))
            elif m == 'MI+': b = est(core.impute(np.c_[D, aux[ix]], im)[:, :p])
            else: b = est(D)
        except Exception: continue
        if not np.isfinite(b).all(): continue
        a += np.array([b != 0, np.abs(b) > .1]); ok += 1
    return a/max(ok, 1), nb-ok
def main_one(n, mech, rate, rep, nb=100):
    s = [n, S.MECH.index(mech), int(rate*100), rep]; B, X, Y, _ = S.make(n, mech, rate, np.random.default_rng(s)); p = len(B); I, J = np.where(~np.eye(p, dtype=bool)); o = []
    for m in METHODS:
        c, f = confidence(Y, m, [31, *s], nb, X); o.append(pd.DataFrame(dict(n=n, mech=mech, rate=rate, rep=rep, method=m, to=I, frm=J, y=(B[I, J] != 0).astype(int), adj=((B+B.T)[I, J] != 0).astype(int), conf=c[0][I, J], conf_thr=c[1][I, J], cc=np.mean(~np.isnan(Y).any(1)), fail=f)))
    return pd.concat(o)
def ext_one(part, sc, n, mech, rate, rep, nb=100):
    s = [99, list(X2.SC).index(sc), n, mech == 'MAR', int(rate*100), rep]; B, X, Y = X2.make(n, mech, rate, np.random.default_rng(s), **X2.SC[sc]); p = len(B); I, J = np.where(~np.eye(p, dtype=bool)); o = []
    for m in METHODS:
        c, f = confidence(Y, m, [int(v) for v in (37, *s)], nb, X); o.append(pd.DataFrame(dict(part=part, scenario=sc, n=n, mech=mech, rate=rate, rep=rep, method=m, y=(B[I, J] != 0).astype(int), conf=c[0][I, J], conf_thr=c[1][I, J], cc=np.mean(~np.isnan(Y).any(1)), fail=f)))
    return pd.concat(o)
OUT = 'results/official'
CELLS = sorted([('main', (n, m, r)) for n in (200, 500, 1500, 5000) for m in S.MECH for r in (.15, .30)]+[('ext', c) for c in X2.CELLS], key=lambda c: (c[1][0] if c[0] == 'main' else c[1][2]*(4 if c[1][1] == 'P12' else 1)))
def run(c, r, nb=100): return (main_one if c[0] == 'main' else ext_one)(*c[1], r, nb)
if __name__ == '__main__':
    import official as O   # workers must import this module, otherwise the compatibility patch is missing there
    import ctypes; ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)   # below normal: keeps the computer usable
    if sys.argv[1] == 'time':
        J = [c for c in CELLS if c[0] == 'ext' or c[1][1] == 'MNAR' and c[1][2] == .3]
        def f(c): import official as O; t = time.perf_counter(); d = O.run(c, 90000, 2); return c, round((time.perf_counter()-t)/2, 2), int(d.groupby('method').fail.first().sum())
        R = Parallel(14)(delayed(f)(c) for c in J); [print(*r) for r in R]; sys.exit()
    if sys.argv[1] == 'sim':
        os.makedirs(OUT+'/parts', exist_ok=True); t0 = time.time()
        with Parallel(14) as P:
            for c in CELLS:
                f = f'{OUT}/parts/'+c[0]+'_'+'_'.join(map(str, c[1]))+'.pkl'; t = time.time()
                if not os.path.exists(f): pd.concat(P(delayed(O.run)(c, r) for r in range(100))).to_pickle(f+'.tmp'); os.replace(f+'.tmp', f)
                print(os.path.basename(f), round(time.time()-t), 's', 'failed fits', int(pd.read_pickle(f).groupby(['rep', 'method']).fail.first().sum()), 'elapsed', round((time.time()-t0)/60), 'min', flush=True)
        print('done')
