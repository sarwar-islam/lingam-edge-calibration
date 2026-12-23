"""Paired comparison of calibration strategies on data never used for fitting (Amendment 4). Differences in per-dataset log loss; 95% intervals resample graphs.
Strategy kept after the validation step: 'both-clipped' (lowest or tied validation log loss; no overcorrection when n = 5000 was held out)."""
import numpy as np, pandas as pd
d = pd.read_csv('results/audit/cal_perdataset.csv.gz'); c = pd.read_csv('results/audit/cal_final.csv')
def grp(d):
    s, n, r = d.src, d.n, d.rate
    return np.select([s.eq('A-BASE') & r.eq(.3) & d.mech.eq('A'), s.eq('A-BASE') & r.eq(.3), s.eq('A-BASE') & r.eq(.1), s.eq('A-BASE') & r.gt(.4), s.eq('E-A-BASE'), s.eq('E-B-BASE') & n.lt(5000), s.eq('E-B-BASE'), s.eq('E-A-P12'), s.eq('E-A-WEAK'), s.eq('E-A-CONF'), s.eq('A-GAUSS'), s.eq('A-T5'), s.eq('A-DENSE'), s.eq('A-P20')],
      ['02 Same design, new graphs (A)', '03 Other MNAR structures (B, C, D)', '05 Milder: 10% missing', '06 More severe: 50% and 70% missing', '01 Same design, new graphs (first extension)', '04 Unseen n of 800 and 3,000, 22% missing', '07 Unseen n of 10,000', '11 12 variables', '08 Weak non-Gaussianity', '13 Hidden confounder', '09 Gaussian disturbances', '10 Student t(5) disturbances', '14 Denser graphs', '12 20 variables'], '?')
d['group'], c['group'] = grp(d), grp(c); assert (d.group != '?').all(); R = []; rng = np.random.default_rng(1)
for (g, m), q in d.groupby(['group', 'method']):
    w = q.pivot_table(index=['src', 'n', 'mech', 'rate', 'rep'], columns='calibrator', values='ll').rename(columns={'n': 'n-aware'}).rename_axis(columns=None).reset_index(); cg = c[(c.group == g) & (c.method == m)].replace({'calibrator': {'n': 'n-aware'}}).groupby('calibrator')[['gap', 'ece10', 'logloss']].mean()
    for a, b in (('raw', 'both-clipped'), ('global', 'both-clipped'), ('isotonic', 'both-clipped'), ('global', 'n-aware'), ('global', 'miss')):
        x = (w[a]-w[b]).groupby([w.src, w.rep]).mean().values; B = x[rng.integers(0, len(x), (4000, len(x)))].mean(1); R.append(dict(group=g, method=m, a=a, b=b, graphs=len(x), diff=x.mean(), lo=np.quantile(B, .025), hi=np.quantile(B, .975), share=(x > 0).mean(), gap_a=cg.gap[a], gap_b=cg.gap[b], ece_a=cg.ece10[a], ece_b=cg.ece10[b], ll_a=cg.logloss[a], ll_b=cg.logloss[b]))
pd.DataFrame(R).to_csv('results/audit/cal_groups.csv', index=False)
if __name__ == '__main__':
    r = pd.DataFrame(R); pd.set_option('display.width', 230, 'display.max_rows', 300)
    for p in (('raw', 'both-clipped'), ('global', 'both-clipped'), ('global', 'miss')): print(p); print(r[(r.a == p[0]) & (r.b == p[1])].drop(columns=['a', 'b']).round(4).to_string())
    # separate calibration and discrimination metrics, main study, MNAR (Table S3); weights-only contrast of Section 8
    import glob, audit_cal as AC
    q = pd.concat([pd.read_pickle(f) for f in sorted(glob.glob('results/official/parts/main_MNAR*.pkl')) or sorted(glob.glob('results/official/parts/main_*.pkl'))]); q = q[q.mech == 'MNAR']; pd.DataFrame([dict(method=k[0], n=k[1], **AC.metrics(g.conf, g.y)) for k, g in q.groupby(['method', 'n'])]).to_csv('results/audit/main_metrics.csv', index=False)
    b = pd.read_pickle('results/audit/abl_perdataset.pkl').set_index(['n', 'rep', 'method']).brier.unstack(); W = []
    for n in (500, 1500, 5000): x = (b.loc[n]['LD.T']-b.loc[n]['U.T']).values; B = x[rng.integers(0, len(x), (4000, len(x)))].mean(1); W.append(dict(n=n, contrast='unweighted minus weighted edge step, same order and rows', mean=x.mean(), lo=np.quantile(B, .025), hi=np.quantile(B, .975), median=np.median(x), share=(x > 0).mean()))
    pd.DataFrame(W).to_csv('results/audit/ablation_weights_only.csv', index=False); print(pd.DataFrame(W).round(4).to_string())
