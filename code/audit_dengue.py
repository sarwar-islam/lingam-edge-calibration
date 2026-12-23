"""Amendment 4, dengue sensitivity: imputed ALT shifted by delta SD (pattern-mixture MNAR), one hospital left out, HCT or Hb left out. B = 500."""
import official as O, load_bd, core, numpy as np, pandas as pd
from joblib import Parallel, delayed
V = load_bd.V
def job(name, kw, m, delta, drop, s, nb=50):
    import official as O; x, Z, _ = load_bd.load(**kw); v = [i for i, a in enumerate(V) if a != drop]; Z = Z[:, v]; p = len(v); A = np.zeros((p, p)); n = len(Z); ib = np.random.default_rng([53, s]); im = np.random.default_rng([54, s]); np.random.seed(5500+s); ok = 0
    for _ in range(nb):
        D = Z[ib.integers(0, n, n)]
        if m == 'LD': D = D[~np.isnan(D).any(1)]
        if m == 'MI': M = np.isnan(D); D = core.impute(D, im); j = p-1; D[M[:, j], j] += delta
        try: b = O.est(D)
        except Exception: continue
        A += b != 0; ok += 1
    I, J = np.where(~np.eye(p, dtype=bool)); return pd.DataFrame(dict(setting=name, method=m, delta=delta, n=n, frm=[V[v[j]] for j in J], to=[V[v[i]] for i in I], k=A[I, J], ok=ok))
if __name__ == '__main__':
    J = [(f'delta', {}, 'MI', d, None) for d in (-1., -.5, 0., .5, 1.)]
    for h in ('DMC', 'CMC', 'MMCH'): J += [(f'without {h}', dict(sites=tuple(s for s in ('DMC', 'CMC', 'MMCH') if s != h)), m, 0., None) for m in ('LD', 'MI', 'MLINGAM')]
    J += [(f'without {v}', {}, m, 0., v) for v in ('HCT', 'Hb') for m in ('LD', 'MI', 'MLINGAM')]
    r = pd.concat(Parallel(4)(delayed(job)(*j, s) for j in J for s in range(10))); r = r.groupby(['setting', 'method', 'delta', 'n', 'frm', 'to'])[['k', 'ok']].sum().reset_index(); r['conf'] = r.k/r.ok; r.to_csv('results/audit/dengue_sensitivity.csv', index=False)
    r['edge'] = r.frm+'>'+r.to; pd.set_option('display.width', 220); print(r[r.setting == 'delta'].pivot(index='edge', columns='delta', values='conf').query('index.str.len()>0').loc[lambda t: t.max(axis=1) > .3].round(2).to_string()); q = r[r.setting != 'delta'].pivot(index='edge', columns=['setting', 'method'], values='conf'); print(q[q.max(axis=1) > .45].round(2).to_string()); print('max into Age', r[r.to == 'Age'].conf.max())
