"""Independent recomputation of the Amendment 5 tests from the raw files, and regeneration of a few datasets in a new process."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, scipy.stats as st
P = 'results/audit2/parts/'; rd = lambda k, n, m='A', r='0.3': pd.read_pickle(f'{P}{k}_BASE_{n}_{m}_{r}.pkl'); B = lambda d: ((d.conf-d.y)**2).groupby([d.rep, d.method]).mean().unstack()
def gap(d): q = d[(d.method == 'LD') & (d.conf >= .5)]; return (q.conf-q.y).groupby(q.rep).mean()
S = {(n, m): rd('std', n, m) for n in (500, 5000) for m in 'ABCD'}; E = {m: B(S[(5000, m)]) for m in 'ABCD'}; A = B(rd('abl', 5000)); s = B(rd('std', 200)); x = lambda m: E[m].MI-E[m].FULL
L = [A['P.P']-A['P.Pw'], A['P.T0']-A['P.T'], E['A'].LD-E['A'].FULL, x('A'), s.LD-s.MLINGAM, x('C')-x('A'), x('D')-x('A')]+[(gap(S[(5000, m)])-gap(S[(500, m)])).dropna() for m in 'ABCD']+[A['P.P']-A['P.T']]
t = pd.read_csv('results/audit2/tests_P.csv'); p = np.array([st.wilcoxon(v, alternative='greater').pvalue for v in L]); o = np.argsort(p); h = np.empty(12); c = 0
for i, j in enumerate(o): c = max(c, min(1, p[j]*(12-i))); h[j] = c
print('largest difference: mean', max(abs(v.mean()-m) for v, m in zip(L, t['mean'])), 'Holm p', abs(h-t.p_holm).max())
if __name__ == '__main__':
    import audit2_sim as S2; w = 0
    for c, r in ((('std', 'BASE', 500, 'D', .3), 1007), (('abl', 'BASE', 500, 'A', .3), 1011), (('hard', 'COMBO', 1500, 'D', .4), 1003)): d = pd.read_pickle(P+'_'.join(map(str, c))+'.pkl'); w = max(w, np.abs(d[d.rep == r].conf.values-S2.run(*c, r).conf.values).max())
    print('regenerated datasets, largest difference in confidence:', w)
