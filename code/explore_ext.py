"""Exploratory follow-up to Amendment 2 (not pre-specified): where does the aware calibrator lose, and how does MI compare? Two-sided, Holm-adjusted."""
import sys, re, numpy as np, pandas as pd
from scipy.stats import wilcoxon
src = open('code/analyze_ext.py', encoding='utf8').read().split('def cal(')[0].replace("src, out = sys.argv[1], sys.argv[2]", "src, out = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ('results/ext/*.pkl', 'results')"); exec(src)
W = d.groupby(D+['method'])[['b', 'll_conf', 'll_iso', 'll_aware']].mean().unstack(); T = []
def add(name, s, m, n, a, b): v = (a-b).values; bs = rng.choice(v, (2000, len(v))).mean(1); T.append([name, s, m, n, len(v), v.mean(), *np.quantile(bs, [.025, .975]), wilcoxon(v).pvalue])
for s in ('BASE', 'P12', 'WEAK', 'CONF'):
    for m in MM: x = W.loc[('A', s)]; add('log loss: score-only minus aware', s, m, 'all', x[('ll_iso', m)], x[('ll_aware', m)])
    for n in (500, 1500, 5000): x = W.loc[('A', s, n)]; add('Brier: MI minus m-LiNGAM', s, '', n, x[('b', 'MI')], x[('b', 'MLINGAM')])
for me in ('MAR', 'MNAR'):
    for n in (800, 3000, 10000): x = W.loc[('B', 'BASE', n, me)]; add('Brier: MI minus m-LiNGAM', 'unseen '+me, '', n, x[('b', 'MI')], x[('b', 'MLINGAM')])
T = pd.DataFrame(T, columns=['contrast', 'setting', 'method', 'n', 'N', 'mean_diff', 'lo', 'hi', 'p']); o = np.argsort(T.p.values); T.loc[T.index[o], 'p_holm'] = np.minimum(np.maximum.accumulate(T.p.values[o]*(len(T)-np.arange(len(T)))), 1)
T.to_csv(out+'/explore_ext.csv', index=False); pd.set_option('display.width', 200); print(T.round(4).to_string())
