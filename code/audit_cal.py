"""Amendment 4, calibration study. All maps are fitted on the main study (package results) only.
Strategies share one functional form (logistic regression on a spline of the logit score) so that only the added context differs:
global; +n; +missing share; +both; both with n and share clipped to the training range. Isotonic is the reference score-only map.
Choice of strategy: graphs 70-99 of the main study. Final evaluation: datasets never used for fitting. Output: results/audit/cal_*.csv"""
import glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
MM = ('LD', 'MI', 'MLINGAM'); rd = lambda g: pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(g))], ignore_index=True)
lg = lambda c: np.log((c+.005)/(1.005-c)); KN = [-3, -1, 1, 3]; STR = ['global', 'n', 'miss', 'both', 'both-clipped']
def base(c): s = lg(np.asarray(c)); return np.c_[s, *[np.maximum(s-k, 0) for k in KN]]
def design(g, kind, lim=None):
    H = base(g.conf); n, m = np.log(g.n.values.astype(float)), 1-g.cc.values
    if kind == 'both-clipped': n, m = np.clip(n, *lim[0]), np.clip(m, *lim[1])
    c = {'global': [], 'n': [n], 'miss': [m]}.get(kind, [n, m]); return np.hstack([H]+[np.c_[x, H*x[:, None]] for x in c])
class Cal:
    def __init__(s, g, kind): s.lim = [(np.log(g.n.min()), np.log(g.n.max())), tuple(np.quantile(1-g.cc, [0, 1]))]; s.k = kind; X = design(g, kind, s.lim); s.mu, s.sd = X.mean(0), X.std(0); s.f = LogisticRegression(C=100, max_iter=2000).fit((X-s.mu)/s.sd, g.y)
    def __call__(s, g): return s.f.predict_proba((design(g, s.k, s.lim)-s.mu)/s.sd)[:, 1]
def maps(g): r = {'raw': lambda q: q.conf.values, 'isotonic': (lambda f: lambda q: f.predict(q.conf.values))(IsotonicRegression(out_of_bounds='clip').fit(g.conf, g.y))}; r.update({k: Cal(g, k) for k in STR}); return r
def ece(c, y, k=10, mass=False):
    b = np.minimum((c*k).astype(int), k-1) if not mass else pd.qcut(pd.Series(c).rank(method='first'), k, labels=False).values; return np.abs(np.bincount(b, c-y, k)).sum()/len(c)
def metrics(c, y):
    c, y = np.asarray(c, float), np.asarray(y, float); q = np.clip(c, 1e-3, 1-1e-3); b = np.minimum((c*10).astype(int), 9); N = np.bincount(b, minlength=10); o = np.bincount(b, y, 10)/np.maximum(N, 1); p = np.bincount(b, c, 10)/np.maximum(N, 1); s = c >= .5
    L = LogisticRegression(C=1e6).fit(np.log(q/(1-q))[:, None], y); off = np.log(q/(1-q)); a = 0.
    for _ in range(50): m = 1/(1+np.exp(-(a+off))); a += (y-m).sum()/(m*(1-m)).sum()
    r = np.argsort(np.argsort(c, kind='stable')); auc = (pd.Series(c).rank().values[y == 1].sum()-y.sum()*(y.sum()+1)/2)/(y.sum()*(1-y).sum())
    return dict(brier=((c-y)**2).mean(), reliability=(N*(p-o)**2).sum()/len(c), resolution=(N*(o-y.mean())**2).sum()/len(c), uncertainty=y.mean()*(1-y.mean()), logloss=-(y*np.log(q)+(1-y)*np.log(1-q)).mean(), intercept=a, slope=L.coef_[0, 0], auc=auc, ece10=ece(c, y), ece5=ece(c, y, 5), ece20=ece(c, y, 20), ece_mass=ece(c, y, 10, True), gap=(c-y)[s].mean(), n_edges=len(c))
if __name__ == '__main__':
    tr = rd('results/official/parts/main_*.pkl'); V = []
    for m in MM:
        g = tr[tr.method == m]; a, b = g[g.rep < 70], g[g.rep >= 70]
        for k, f in maps(a).items(): V.append(dict(split='validation', method=m, calibrator=k, **metrics(f(b), b.y)))
        for hold, kind in ((5000, 'extrapolation'), (200, 'extrapolation'), (1500, 'interpolation')):
            a2, b2 = a[a.n != hold], b[b.n == hold]
            for k, f in maps(a2).items(): V.append(dict(split=f'{kind}: n={hold} left out', method=m, calibrator=k, **metrics(f(b2), b2.y)))
    V = pd.DataFrame(V); V.to_csv('results/audit/cal_validation.csv', index=False); pd.set_option('display.width', 220); print(V.pivot_table(index=['split', 'method'], columns='calibrator', values='logloss').round(4).to_string()); print(V.pivot_table(index=['split', 'method'], columns='calibrator', values='gap').round(3).to_string())
    T = [rd('results/official/parts/ext_*.pkl').assign(src=lambda d: 'E-'+d.part+'-'+d.scenario)]
    if glob.glob('results/audit/parts/std_*.pkl'): T.append(rd('results/audit/parts/std_*.pkl').assign(src=lambda d: 'A-'+d.design))
    te = pd.concat(T, ignore_index=True); R = []; D = []
    for m in MM:
        F = maps(tr[tr.method == m])
        for k, g in te[te.method == m].groupby(['src', 'n', 'mech', 'rate']):
            for c, f in F.items():
                p = f(g); R.append(dict(zip(('src', 'n', 'mech', 'rate'), k), method=m, calibrator=c, **metrics(p, g.y))); q = np.clip(p, 1e-3, 1-1e-3)
                D.append(pd.DataFrame(dict(rep=g.rep, ll=-(g.y*np.log(q)+(1-g.y)*np.log(1-q)))).groupby('rep').ll.mean().reset_index().assign(**dict(zip(('src', 'n', 'mech', 'rate'), k)), method=m, calibrator=c))
    pd.DataFrame(R).to_csv('results/audit/cal_final.csv', index=False); pd.concat(D).to_csv('results/audit/cal_perdataset.csv.gz', index=False); print('final rows', len(R))
