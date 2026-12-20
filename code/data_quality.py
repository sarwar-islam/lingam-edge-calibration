"""Internal-consistency audit of the Jamalpur file -> results/data_quality.csv"""
import pandas as pd, numpy as np, glob
from scipy import stats
d = pd.read_csv(glob.glob('data/raw/*.csv')[0]); d.columns = ['sex','age','hb','neu','lym','mono','eos','rbc','hct','mcv','mch','mchc','rdw','plt','mpv','pdw','pct','wbc','result']
d = d.drop_duplicates(); print('rows', len(d)); R = []
def chk(name, calc, rep, tol):
    e = (calc/rep-1).abs(); R.append([name, np.corrcoef(stats.rankdata(calc), stats.rankdata(rep))[0, 1], e.median(), (e <= tol).mean()])
chk('MCHC = 100 Hb/HCT (no RBC needed)', 100*d.hb/d.hct, d.mchc, .05)
chk('MCHC = 100 MCH/MCV', 100*d.mch/d.mcv, d.mchc, .05)
chk('HCT = MCV*RBC/10 (RBC is rounded)', d.mcv*d.rbc/10, d.hct, .13)
chk('MCH = 10 Hb/RBC (RBC is rounded)', 10*d.hb/d.rbc, d.mch, .13)
chk('PCT = PLT*MPV/1e7', d.plt*d.mpv/1e7, d.pct, .10)
R = pd.DataFrame(R, columns=['identity', 'spearman_calc_vs_reported', 'median_rel_error', 'share_within_tolerance']); R.to_csv('results/data_quality.csv', index=False); print(R.round(3).to_string())
s = d[['neu','lym','mono','eos']].sum(axis=1); print('differential sum', s.describe().round(2).to_dict(), 'share 98-101:', ((s>=98)&(s<=101)).mean().round(3))
num = d.drop(columns=['sex','result']); print(num.corr('spearman').round(2).to_string())
for r, g in num.groupby(d.result): print(r, len(g), g.median().round(2).to_dict())
print('excess kurtosis', stats.kurtosis(num.drop(columns='pct')).round(2), '(uniform = -1.2)')
print('PCT>1:', (d.pct > 1).sum())
