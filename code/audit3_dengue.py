"""Exploratory: corrected m-LiNGAM edge step on the dengue data, same rows as the package fit. B = 500."""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
def job(s, nb=50):
    import audit3_sim as S3, load_bd, lingam.missingness_lingam as ML; _, Z, _ = load_bd.load(); r = np.random.default_rng([107, s]); n, p = Z.shape; A = {k: np.zeros((p, p)) for k in ('P', 'P.cor')}; ok = 0
    for _ in range(nb):
        D = Z[r.integers(0, n, n)]
        try: S3.S2.M.update(mode=None, cache=None); m = ML.mLiNGAM().fit(D); c = S3.edge(D, m, 'c', 'Lw', .99)
        except Exception: continue
        A['P'] += m.adjacency_matrix_ != 0; A['P.cor'] += c != 0; ok += 1
    return A, ok
if __name__ == '__main__':
    import audit3_dengue as D3, load_bd; R = Parallel(int(os.environ.get('JOBS', 2)))(delayed(D3.job)(s) for s in range(10)); k = sum(r[1] for r in R); V = load_bd.V; o = pd.DataFrame([dict(edge=f'{V[j]}>{V[i]}', package=sum(r[0]['P'][i, j] for r in R)/k, corrected=sum(r[0]['P.cor'][i, j] for r in R)/k) for i in range(6) for j in range(6) if i != j]); o.to_csv('results/audit3/dengue.csv', index=False); print('fits', k); print(o[(o.package > .3) | (o.corrected > .3)].round(2).to_string()); print('largest change', (o.package-o.corrected).abs().max(), 'into Age', o[o.edge.str.endswith('>Age')].iloc[:, 1:].max().to_dict())
