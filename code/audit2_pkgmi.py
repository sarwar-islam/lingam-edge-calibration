"""Amendment 5 addition: the package's bootstrap_with_imputation against our one-draw imputation, same graphs. Usage: audit2_pkgmi.py time | run"""
import os, sys, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit2_sim as S2, official as O, audit_sim as A, numpy as np, pandas as pd, warnings
from lingam.tools import bootstrap_with_imputation
from joblib import Parallel, delayed
def job(mech, rep, nb=100, k=5):
    import audit2_pkgmi; warnings.filterwarnings('ignore'); B, X, Y, _, _ = A.make('BASE', 1500, mech, .3, rep); a = bootstrap_with_imputation(Y, nb, n_repeats=k, random_state=rep)[1]; a = np.asarray(a); c = (np.abs(a) > 0).mean((0, 1)); c2, f = O.confidence(Y, 'MI', [91, 0, rep], nb, X); p = len(B); I, J = np.where(~np.eye(p, dtype=bool))
    return pd.concat([pd.DataFrame(dict(mech=mech, rep=rep, method=m, y=(B[I, J] != 0).astype(int), conf=v[I, J])) for m, v in (('package, 5 draws', c), ('ours, 1 draw', c2[0]), ('full', O.confidence(Y, 'FULL', [91, 0, rep], nb, X)[0][0]))])
if __name__ == '__main__':
    if sys.argv[1] == 'time': t = time.time(); d = job('A', 5999, 4); print('s per dataset at 100:', round((time.time()-t)*25), d.groupby('method').conf.mean().to_dict())
    else: d = pd.concat(Parallel(14)(delayed(job)(m, r) for m in 'AC' for r in range(1000, 1040))); d.to_pickle('results/audit2/pkgmi.pkl'); print('done', len(d))
