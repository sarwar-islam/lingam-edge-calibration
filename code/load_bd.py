"""Load and clean the Bangladesh 2025 file. Rules fixed in the protocol amendment."""
import sys, os, io, contextlib; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
F = 'data/candidates/bd2025/journal.pntd.0014661.s001.xlsx'; V = ['Age', 'Hb', 'HCT', 'logWBC', 'logPLT', 'logALT']
def load(sites=('DMC', 'CMC', 'MMCH'), drop_ratio=False):
    a = sys.argv; sys.argv = ['x', F]
    with contextlib.redirect_stdout(io.StringIO()): import peek; t = peek.sheet('xl/worksheets/sheet1.xml')
    sys.argv = a; d = t.iloc[2:]; d = d[~d.iloc[:, 1:].duplicated()]; q = lambda k: pd.to_numeric(d[k], errors='coerce')
    x = pd.DataFrame({'Age': q(5), 'Hb': q(72), 'HCT': q(71), 'logWBC': np.log(q(73).where(q(73) <= 100000)), 'logPLT': np.log(q(74)), 'logALT': np.log(q(75)), 'site': d[1], 'sev': d[77]})
    x = x[x.site.isin(sites) & x.Age.notna()]
    if drop_ratio: r = x.HCT/x.Hb; x = x[~((r < 2.2) | (r > 4))]
    Z = x[V] - x.groupby('site')[V].transform('mean'); Z = Z/Z.std()          # site-centred, standardised on observed values
    aux = np.c_[(x.sev == 'severe'), x.sev.str.startswith('with w'), *[(x.site == s) for s in sites[1:]]].astype(float)
    return x.reset_index(drop=True), Z.values, aux
if __name__ == '__main__':
    from scipy import stats
    x, Z, aux = load(); print(len(x), 'missing %', (np.isnan(Z).mean(0)*100).round(1), 'complete', (~np.isnan(Z).any(1)).sum(), x.sev.value_counts().to_dict(), aux.mean(0).round(2))
    print('raw WBC >100000 set missing; ALT missing by site', (x.logALT.isna().groupby(x.site).mean()*100).round(1).to_dict())
    for i, v in enumerate(V): z = Z[~np.isnan(Z[:, i]), i]; print(v, len(z), 'skew', stats.skew(z).round(2), 'ex.kurt', stats.kurtosis(z).round(2), 'Shapiro p', f'{stats.shapiro(z)[1]:.2g}')
