"""Amendment 5, dengue: dataset audit, and the main analysis with Delta hospital included (B = 500). Output: results/audit2/dengue_*.csv"""
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import official as O, load_bd, numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy import stats
SITES = ('DMC', 'CMC', 'MMCH', sys.argv[1] if len(sys.argv) > 1 else 'Delta')
def job(m, s, nb=50):
    import official as O; _, Z, _ = load_bd.load(sites=SITES); c, f = O.confidence(Z, m, [61, s], nb); return m, c[0]*(nb-f), nb-f
if __name__ == '__main__':
    import io, contextlib; a = sys.argv; sys.argv = ['x', load_bd.F]
    with contextlib.redirect_stdout(io.StringIO()): import peek; t = peek.sheet('xl/worksheets/sheet1.xml')
    sys.argv = a; print('header', t.iloc[0:2, [0, 1, 5, 71, 72, 73, 74, 75, 77]].to_string()); d = t.iloc[2:]; print('rows', len(d), 'exact duplicates', d.iloc[:, 1:].duplicated().sum()); print(d[1].value_counts().to_dict()); n = lambda k: pd.to_numeric(d[k], errors='coerce')
    q = pd.DataFrame({'site': d[1], 'Age': n(5), 'Hb': n(72), 'HCT': n(71), 'WBC': n(73), 'PLT': n(74), 'ALT': n(75)}); r = q.set_index('site').isna().groupby(level=0).mean().mul(100).round(1); r.insert(0, 'patients', q.site.value_counts()); r.loc['all'] = [len(q), *q.iloc[:, 1:].isna().mean().mul(100).round(1)]; print(r.to_string()); r.to_csv('results/audit2/dengue_missing.csv'); print('WBC>1e5', (q.WBC > 1e5).sum(), 'ALT seen at each site', q.groupby('site').ALT.count().to_dict()); print(q.describe().round(2).to_string())
def main():
    x, Z, _ = load_bd.load(sites=SITES); print('with Delta: n', len(x), 'complete', (~np.isnan(Z).any(1)).sum(), 'ALT missing', np.isnan(Z[:, 5]).mean().round(3)); p = len(load_bd.V); I, J = np.where(~np.eye(p, dtype=bool)); R = Parallel(2)(delayed(job)(m, s) for m in ('LD', 'MI', 'MLINGAM') for s in range(10)); o = []
    for m in ('LD', 'MI', 'MLINGAM'): c = sum(r[1] for r in R if r[0] == m)/sum(r[2] for r in R if r[0] == m); o.append(pd.DataFrame(dict(method=m, n=len(x), frm=[load_bd.V[j] for j in J], to=[load_bd.V[i] for i in I], conf=c[I, J])))
    o = pd.concat(o); o.to_csv('results/audit2/dengue_delta.csv', index=False); b = pd.read_csv('results/official/bd_edges.csv').query("setting == 'main'"); w = o.merge(b[['method', 'frm', 'to', 'conf']], on=['method', 'frm', 'to'], suffixes=('_with', '_without')); w['edge'] = w.frm+'>'+w.to; print(w[w[['conf_with', 'conf_without']].max(axis=1) > .4].pivot(index='edge', columns='method', values=['conf_without', 'conf_with']).round(2).to_string()); print('largest change', w.assign(d=(w.conf_with-w.conf_without).abs()).nlargest(4, 'd')[['edge', 'method', 'conf_without', 'conf_with']].round(2).to_string()); print('max into Age', o[o.to == 'Age'].conf.max())
if __name__ == '__main__': main()
