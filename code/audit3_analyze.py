"""Analysis of the corrected edge step (Amendment 6). Output: results/audit3/*.csv"""
import glob, os, sys, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import audit_analyze_prep as AP, audit_cal as AC; from audit2_analyze import eff, holm
O = 'results/audit3/'; d = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(O+'parts/*.pkl'))], ignore_index=True); q = AP.prep(d); K = ['design', 'n', 'mech', 'rate']; W = q.set_index(K+['rep', 'method']).brier.unstack(); b = lambda n, m: W.loc[('BASE', n, m, .3)]; T = []
for h, c, n, x, y in (('Q1', 'Package minus minimal', 5000, 'P', 'P.min'), ('Q2', 'Package minus corrected', 5000, 'P', 'P.cor'), ('Q3', 'Package minus corrected', 1500, 'P', 'P.cor'), ('Q4', 'LD minus corrected', 5000, 'LD', 'P.cor')): T.append(dict(H=h, contrast=c, n=n, **eff(b(n, 'A')[x]-b(n, 'A')[y], 'A6'+h, 'greater')))
T = holm(pd.DataFrame(T)); T['grade'] = np.where((T.p_holm < .05) & (T.lo > 0), 'Supported', np.where(T.p_holm < .05, 'Partly', 'Not supported')); T.to_csv(O+'tests_Q.csv', index=False)
N = []
for n, m in ((200, 'A'), (500, 'A'), (5000, 'B'), (5000, 'C'), (5000, 'D')): e = eff(b(n, m)['P.cor']-b(n, m).P, f'A6ni{n}{m}'); N.append(dict(H='Q5', mech=m, n=n, **e, met=e['hi'] < .002))
N = pd.DataFrame(N); N.to_csv(O+'noninferiority.csv', index=False); E = []
for k, w in W.groupby(level=[0, 1, 2, 3]):
    for x, y in (('P', 'P.min'), ('P', 'P.cor'), ('P.min', 'P.cor'), ('P', 'ours.t'), ('P.cor', 'ours.t'), ('P.cor', 'T.cor'), ('LD', 'P.cor'), ('MI', 'P.cor'), ('P', 'FULL'), ('P.cor', 'FULL')): E.append(dict(zip(K, k), contrast=f'{x} - {y}', **eff(w[x]-w[y], f'A6{k}{x}{y}')))
E = pd.DataFrame(E); E.to_csv(O+'effects.csv', index=False); C = []
for k, g in d.groupby(K+['method']): w = q[(q[K+['method']] == list(k)).all(axis=1)]; C.append(dict(zip(K+['method'], k), graphs=len(w), brier_se=w.brier.std()/len(w)**.5, shd=w.shd.mean(), fp=w.fp.mean(), fn=w.fn.mean(), hfp100=w.hfp.mean()*100, fail=w.fail.sum(), **AC.metrics(g.conf, g.y)))
C = pd.DataFrame(C); C.to_csv(O+'cells.csv', index=False); r = np.random.default_rng(6); S = []
for n in (1500, 5000):
    w = b(n, 'A'); i = r.integers(0, len(w), (20000, len(w))); f = lambda v: v.values[i].mean(1); den = f(w.P-w['ours.t'])
    for v in ('P.min', 'P.cor'): s = f(w.P-w[v])/den; S.append(dict(n=n, variant=v, share=(w.P-w[v]).mean()/(w.P-w['ours.t']).mean(), lo=np.quantile(s, .025), hi=np.quantile(s, .975)))
S = pd.DataFrame(S); S.to_csv(O+'share.csv', index=False); pd.set_option('display.width', 220, 'display.max_rows', 300, 'display.max_columns', 30); P = lambda t: print(t.round(4).to_string(), '\n')
P(T); P(N); P(S); P(C.pivot_table(index=K, columns='method', values='brier')); P(C.pivot_table(index=K, columns='method', values='gap')); P(C.pivot_table(index=K, columns='method', values='fail')); P(E[['design', 'n', 'mech', 'contrast', 'mean', 'lo', 'hi', 'median', 'share_pos']])
