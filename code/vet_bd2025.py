import sys; sys.argv = ['x', 'data/candidates/bd2025/journal.pntd.0014661.s001.xlsx']; sys.path.insert(0, 'code')
import peek, pandas as pd, numpy as np; from scipy import stats
t = peek.sheet('xl/worksheets/sheet1.xml'); d = t.iloc[2:].copy(); d.columns = t.iloc[1].astype(str).str.encode('ascii', 'ignore').str.decode('ascii').str.strip()
print('rows', len(d), 'dup rows excl. serial', d.iloc[:, 1:].duplicated().sum(), 'dup serial', d['Serial No.'].duplicated().sum()); c = list(d.columns); L = {'age': c[5], 'weight': c[8], 'bmi': c[10], 'hct': c[71], 'hb': c[72], 'wbc': c[73], 'plt': c[74], 'alt': c[75], 'ast': c[76], 'days': c[3]}
x = pd.DataFrame({k: pd.to_numeric(d[v], errors='coerce') for k, v in L.items()}); nonnum = {k: d[v].notna().sum()-x[k].notna().sum() for k, v in L.items()}; print('non-numeric', nonnum)
x['site'] = d[c[1]].values; x['sev'] = d[c[77]].values; x['out'] = d[c[79]].values
print(x.describe().T.round(2).to_string()); print('missing %', (x.isna().mean()*100).round(1).to_dict())
num = x[['age', 'bmi', 'days', 'hb', 'hct', 'wbc', 'plt', 'alt', 'ast']]; print(num.corr('spearman').round(2).to_string())
g = x.dropna(subset=['hb', 'hct']); r = g.hct/g.hb; print('Hb-HCT n', len(g), 'pearson', g.hb.corr(g.hct).round(3), 'spearman', g.hb.corr(g.hct, 'spearman').round(3)); print('HCT/Hb ratio', r.describe().round(2).to_dict(), 'share 2.6-3.4', r.between(2.6, 3.4).mean().round(3))
ok = g[r.between(2.2, 4)]; print('after removing ratio outliers', len(ok), ok.hb.corr(ok.hct).round(3)); print('by site', {s: (len(q), round(q.hb.corr(q.hct, 'spearman'), 2)) for s, q in g.groupby('site')})
a = x.dropna(subset=['alt', 'ast']); print('ALT-AST n', len(a), 'spearman', a.alt.corr(a.ast, 'spearman').round(3))
for k in ('alt', 'ast', 'hct', 'hb', 'wbc', 'plt'):
    m = x[k].isna(); print(k, 'missing% by severity', (m.groupby(x.sev).mean()*100).round(1).to_dict(), 'p', f"{stats.chi2_contingency(pd.crosstab(m, x.sev))[1]:.2g}", '| by site', (m.groupby(x.site).mean()*100).round(1).to_dict())
m = x.alt.isna(); print('ALT missing vs platelet: median plt missing/observed', x.plt[m].median(), x.plt[~m].median(), 'MWU p', f"{stats.mannwhitneyu(x.plt[m].dropna(), x.plt[~m].dropna())[1]:.2g}")
print('complete rows: hb,hct,wbc,plt', x[['hb', 'hct', 'wbc', 'plt']].dropna().shape[0], '+age', x[['age', 'hb', 'hct', 'wbc', 'plt']].dropna().shape[0], '+alt', x[['age', 'hb', 'hct', 'wbc', 'plt', 'alt']].dropna().shape[0], '+alt+ast', x[['age', 'hb', 'hct', 'wbc', 'plt', 'alt', 'ast']].dropna().shape[0])
print('excess kurtosis/skew', {k: (round(stats.kurtosis(num[k].dropna()), 1), round(stats.skew(num[k].dropna()), 1)) for k in num})
