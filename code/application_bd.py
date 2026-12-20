"""Bangladesh 2025 application. Stages: 'match' (matched simulation), 'real' (bootstrap on real data), 'report' (recalibrate + tables)."""
import os, sys
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ[v] = '1'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, core, load_bd
from joblib import Parallel, delayed
from scipy.optimize import brentq
from sklearn.isotonic import IsotonicRegression
V = load_bd.V; P = len(V); I, J = np.where(~np.eye(P, dtype=bool)); ALT = 5
def boot(Z, aux, m, rng, nb):
    """Directed-edge counts; '+' methods use severity and site to model missingness / impute."""
    a = np.zeros((P, P)); n = len(Z)
    for _ in range(nb):
        ix = rng.integers(0, n, n); D = Z[ix]; cc = ~np.isnan(D).any(1); E = np.c_[D, aux[ix]] if m.endswith('+') else D
        if m.startswith('MI'): o = core.fit(core.impute(E, rng)[:, :P])
        else: o = core.fit(D[cc], core.est_weights(E) if m.startswith('ML') else None)
        a += core.select(o)[0]
    return a
def real_job(setting, kw, m, s, nb): x, Z, aux = load_bd.load(**kw); return setting, m, boot(Z, aux, m, np.random.default_rng([11, s]), nb), nb, len(Z), int((~np.isnan(Z).any(1)).sum())
def match_job(k, Z, miss, nb=100):
    rng = np.random.default_rng([23, k]); n = len(Z); perm = rng.permutation(P); B = np.zeros((P, P))
    for a in range(P):
        for b in range(a):
            if rng.random() < .4: B[perm[a], perm[b]] = rng.choice([-1, 1])*rng.uniform(.1, 1.)
    pool = [z[~np.isnan(z)] for z in Z.T]; N = np.array([rng.choice(pool[rng.integers(P)], n) for _ in range(P)])   # real marginal shapes
    X = np.linalg.solve(np.eye(P)-B, N).T; X = (X-X.mean(0))/X.std(0); Y = X.copy()
    for i in range(P):
        if miss[i] == 0: continue
        pa = rng.choice([j for j in range(P) if j != i], 2, replace=False); eta = X[:, pa]@(rng.choice([-1, 1], 2)*1.) if i == ALT else np.zeros(n)
        if i == ALT and k % 2: eta = eta+1.*X[:, i]                                                                  # self-masking half
        c = brentq(lambda c: np.mean(1/(1+np.exp(-(eta+c))))-miss[i], -30, 30); Y[rng.random(n) < 1/(1+np.exp(-(eta+c))), i] = np.nan
    return pd.concat([pd.DataFrame(dict(graph=k, selfmask=k % 2, method=m, y=(B[I, J] != 0).astype(int), conf=(boot(Y, None, m, rng, nb)/nb)[I, J])) for m in ('LD', 'MI', 'MLINGAM')])
if __name__ == '__main__':
    stage = sys.argv[1]; OUT = sys.argv[2] if stage == 'report' and len(sys.argv) > 2 else 'results'
    if stage == 'match':
        _, Z, _ = load_bd.load(); miss = np.isnan(Z).mean(0); pd.concat(Parallel(14)(delayed(match_job)(k, Z, miss) for k in range(int(sys.argv[2])))).to_pickle('results/matched_sim.pkl')
    if stage == 'real':
        S = {'main': {}, 'ratio_filtered': dict(drop_ratio=True), 'DMC+CMC': dict(sites=('DMC', 'CMC'))}
        r = Parallel(int(os.environ.get('JOBS', 14)))(delayed(real_job)(k, kw, m, s, 50) for k, kw in S.items() for m in ('LD', 'MI', 'MI+', 'MLINGAM', 'MLINGAM+') for s in range(10)); pd.to_pickle(r, 'results/bd_boot.pkl')
    if stage == 'report':
        r = pd.read_pickle(f'{OUT}/bd_boot.pkl'); d = pd.read_pickle(f'{OUT}/matched_sim.pkl'); iso = {}; R = []
        for m, g in d.groupby('method'):
            tr, te = g[g.graph % 4 < 2], g[g.graph % 4 >= 2]; e = lambda c, y: sum(abs((c-y)[np.minimum((c*10).astype(int), 9) == b].sum()) for b in range(10))/len(y)
            f = IsotonicRegression(out_of_bounds='clip').fit(tr.conf, tr.y); q = f.predict(te.conf); s = te.conf >= .5
            R.append([m, e(te.conf.values, te.y.values), e(q, te.y.values), te.conf[s].mean(), te.y[s].mean(), ((te.conf-te.y)**2).mean(), ((q-te.y)**2).mean()]); iso[m] = IsotonicRegression(out_of_bounds='clip').fit(g.conf, g.y)
        R = pd.DataFrame(R, columns=['method', 'ece_raw', 'ece_recal', 'mean_conf_sel', 'precision_sel', 'brier_raw', 'brier_recal']); R.to_csv(f'{OUT}/matched_calibration.csv', index=False); print(R.round(3).to_string())
        T = []
        for (s, m) in dict.fromkeys((a[0], a[1]) for a in r):
            q = [a for a in r if a[:2] == (s, m)]; c = (sum(a[2] for a in q)/sum(a[3] for a in q))[I, J]
            T.append(pd.DataFrame(dict(setting=s, method=m, n=q[0][4], cc=q[0][5], frm=[V[j] for j in J], to=[V[i] for i in I], conf=c, recal=iso[m.rstrip('+')].predict(c))))
        T = pd.concat(T); T.to_csv(f'{OUT}/bd_edges.csv', index=False); pd.set_option('display.width', 200)
        for s in T.setting.unique():
            t = T[T.setting == s].assign(edge=lambda q: q.frm+' -> '+q.to); print('\n', s, 'n', t.n.iloc[0], 'complete', t.cc.iloc[0]); print(t.pivot_table(index='edge', columns='method', values=['conf', 'recal']).sort_values(('conf', 'MLINGAM+' if 'MLINGAM+' in set(t.method) else 'MLINGAM'), ascending=False).head(14 if s == 'main' else 6).round(2).to_string())
        a = T[T.to == 'Age']; print('\nfalse edges into Age: mean and max confidence'); print(a.groupby(['setting', 'method']).agg(mean=('conf', 'mean'), max=('conf', 'max'), recal_max=('recal', 'max')).round(2).to_string())
