"""Per-dataset summaries (Brier loss, gap, SHD, false edges); copied unchanged from audit_analyze.py so that they can be imported."""
import numpy as np, pandas as pd
def shd(g):
    p = int(g['to'].max())+1; a = np.minimum(g['to'], g.frm)*p+np.maximum(g['to'], g.frm); e = ((g.conf >= .5).astype(int) != g.y); return e.groupby(a).max().sum()
K = ['design', 'n', 'mech', 'rate', 'rep']
def prep(d):
    d['b'] = (d.conf-d.y)**2; s = d.conf >= .5; d['fp'] = s & (d.y == 0); d['fn'] = ~s & (d.y == 1); d['hfp'] = (d.conf >= .9) & (d.y == 0)
    W = d.groupby(K+['method']).agg(brier=('b', 'mean'), fp=('fp', 'sum'), fn=('fn', 'sum'), hfp=('hfp', 'sum'), cc=('cc', 'first'), fail=('fail', 'first')).reset_index(); g = (d.conf-d.y)[s].groupby([d[k][s] for k in K+['method']]).agg(gap='mean', nsel='size').reset_index(); W = W.merge(g, how='left', on=K+['method'])
    c = d.sort_values(K+['method']); p = c.groupby(K+['method'], sort=False).apply(shd).rename('shd').reset_index(); return W.merge(p, on=K+['method'])
