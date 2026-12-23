"""Second audit: analyses that use existing results (part A) and Amendment 5 (part B, needs results/audit2/parts). Usage: audit2_analyze.py A | B. Output: results/audit2/*.csv"""
import glob, os, sys, zlib, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.stats import wilcoxon
import audit_cal as AC
O = 'results/audit2/'; rd = lambda g: pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(g))], ignore_index=True)
def ci(x, key, B=20000):      # one fixed seed per contrast: the same contrast has the same interval in every table
    r = np.random.default_rng(zlib.crc32(key.encode())); x = np.asarray(x, float); return np.quantile(np.concatenate([x[r.integers(0, len(x), (1000, len(x)))].mean(1) for _ in range(B//1000)]), [.025, .975])
def eff(x, key, alt='two-sided'): x = np.asarray(x, float); l, h = ci(x, key); z = (x != 0).any(); return dict(N=len(x), mean=x.mean(), lo=l, hi=h, mcse=x.std(ddof=1)/len(x)**.5, median=np.median(x), dz=x.mean()/x.std(ddof=1) if z else 0., share_pos=(x > 0).mean(), p=wilcoxon(x, alternative=alt).pvalue if z else 1.)
def holm(T): o = np.argsort(T.p.values); T.loc[T.index[o], 'p_holm'] = np.minimum(np.maximum.accumulate(T.p.values[o]*(len(T)-np.arange(len(T)))), 1); return T
def ll(c, y): q = np.clip(c, 1e-3, 1-1e-3); return -(y*np.log(q)+(1-y)*np.log(1-q))
PAIRS = (('LD', 'FULL'), ('MI', 'FULL'), ('MLINGAM', 'FULL'), ('LD', 'MLINGAM'), ('MI', 'MLINGAM'), ('MI', 'LD')); K = ['design', 'n', 'mech', 'rate', 'rep']
def partA():
    m = rd('results/official/parts/main_*.pkl'); W = m.assign(b=(m.conf-m.y)**2).groupby(['mech', 'n', 'rate', 'rep', 'method']).b.mean().unstack(); R = []
    for mech in ('MCAR', 'MAR', 'MNAR', 'SELF'):
        for n in (200, 500, 1500, 5000, '500+', 'all'):
            q = W.loc[mech]; q = q if n == 'all' else q[q.index.get_level_values(0) > 200] if n == '500+' else q.loc[n]
            for r in ('both', .15, .3):
                s = q if r == 'both' else q[q.index.get_level_values('rate') == r]
                for a, b in PAIRS: R.append(dict(mech=mech, n=n, rate=r, contrast=f'{a} - {b}', **eff(s[a]-s[b], f'{mech}{n}{r}{a}{b}')))
    R = pd.DataFrame(R); R.to_csv(O+'effects_main.csv', index=False); print(R[(R.mech == 'MNAR') & (R.contrast == 'LD - MLINGAM')][['n', 'rate', 'N', 'mean', 'lo', 'hi', 'median', 'share_pos', 'p']].round(4).to_string())
    # reliability with graph-resampled intervals, and graph- against edge-level uncertainty of the gap
    m['g'] = m.groupby(['mech', 'n', 'rate', 'rep']).ngroup(); rng = np.random.default_rng(3); R = []; V = []
    for (mech, n, k), q in m.groupby(['mech', 'n', 'method']):
        gi = pd.factorize(q.g)[0]; G = gi.max()+1; b = np.minimum((q.conf.values*10).astype(int), 9); cnt = np.zeros((G, 10)); s = cnt.copy(); c = cnt.copy(); np.add.at(cnt, (gi, b), 1); np.add.at(s, (gi, b), q.y.values); np.add.at(c, (gi, b), q.conf.values)
        w = rng.multinomial(G, np.full(G, 1/G), 2000); acc = (w@s)/np.where(w@cnt == 0, np.nan, w@cnt); lo, hi = np.nanquantile(acc, [.025, .975], axis=0); N = cnt.sum(0)
        for j in range(10): R.append(dict(mech=mech, n=n, method=k, bin=j, N=int(N[j]), graphs=int((cnt[:, j] > 0).sum()), conf=c[:, j].sum()/max(N[j], 1), acc=s[:, j].sum()/max(N[j], 1), lo=lo[j], hi=hi[j]))
        u = cnt[:, 5:].sum(1); d = (c-s)[:, 5:].sum(1); g = (w@d)/(w@u); z = (q.conf-q.y)[q.conf >= .5]; V.append(dict(mech=mech, n=n, method=k, edges=int(u.sum()), gap=d.sum()/u.sum(), lo=np.quantile(g, .025), hi=np.quantile(g, .975), se_graph=g.std(), se_edge=z.std(ddof=1)/len(z)**.5))
    pd.DataFrame(R).to_csv(O+'reliability_ci.csv', index=False); V = pd.DataFrame(V); V['design_effect'] = (V.se_graph/V.se_edge)**2; V.to_csv(O+'gap_ci.csv', index=False); print(V[V.mech == 'MNAR'].round(3).to_string()); print('design effect by method', V.groupby('method').design_effect.median().round(2).to_dict())
    # H4 for imputation, which the original family of tests left out
    sys.argv = ['x', 'results/official/parts/main_*.pkl', os.environ.get('TEMP', '.')]; src = open('code/analyze.py', encoding='utf8').read(); i, j = src.index('# recalibration, two-fold'), src.index('rec = []; half'); ns = dict(np=np, LogisticRegression=__import__('sklearn.linear_model', fromlist=['x']).LogisticRegression, IsotonicRegression=__import__('sklearn.isotonic', fromlist=['x']).IsotonicRegression); exec(src[i:j], ns); R = []
    for k in ('LD', 'MI', 'MLINGAM'):
        q = m[m.method == k]; P = []
        for a, b in ((q[q.rep < 50], q[q.rep >= 50]), (q[q.rep >= 50], q[q.rep < 50])): p = ns['fit_pred'](a, b); P.append(b[['g']].assign(**{c: ll(v, b.y.values) for c, v in p.items()}))
        P = pd.concat(P).groupby('g').mean()
        for a, b in (('raw', 'isotonic'), ('platt', 'aware'), ('isotonic', 'aware')): R.append(dict(method=k, contrast=f'{a} - {b}', **eff(P[a]-P[b], f'H4{k}{a}{b}')))
    R = pd.DataFrame(R); R.to_csv(O+'h4_all_methods.csv', index=False); print(R.round(5).to_string())
def partB():
    import audit_analyze_prep as AP
    S = rd(O+'parts/std_*.pkl'); A = rd(O+'parts/abl_*.pkl'); H = rd(O+'parts/hard_*.pkl'); Q = AP.prep(S); QA = AP.prep(A); QH = AP.prep(H); B = Q.set_index(K+['method']).brier.unstack(); BA = QA.set_index(['n', 'rep', 'method']).brier.unstack(); G = Q[Q.method == 'LD'].set_index(['mech', 'n', 'rep']).gap; b = lambda n, m: B.loc[('BASE', n, m, .3)]
    old = pd.read_csv('results/audit/structure_effects.csv').set_index(['design', 'n', 'mech', 'contrast', 'rate'])['mean']; oM = pd.read_csv('results/audit/tests_M.csv')['mean']; oA = pd.read_csv('results/audit/ablation_effects.csv').set_index(['n', 'contrast'])['mean']; T = []; e = lambda m: b(5000, m).MI-b(5000, m).FULL
    def add(h, c, x, o): T.append(dict(H=h, contrast=c, earlier=o, **eff(x.dropna(), 'A5'+c, 'greater')))
    a = b(5000, 'A'); add('P1', 'Package minus weights in second lasso', BA.loc[5000]['P.P']-BA.loc[5000]['P.Pw'], np.nan); add('P2', 'Our edge step: without minus with weights', BA.loc[5000]['P.T0']-BA.loc[5000]['P.T'], np.nan)
    add('P3', 'LD minus full data, A', a.LD-a.FULL, old[('BASE', 5000, 'A', 'LD - FULL', .3)]); add('P3', 'BI minus full data, A', a.MI-a.FULL, old[('BASE', 5000, 'A', 'MI - FULL', .3)]); add('P3', 'LD minus m-LiNGAM, A, n = 200', b(200, 'A').LD-b(200, 'A').MLINGAM, np.nan)
    add('P3', 'BI excess loss, C minus A', e('C')-e('A'), oM[1]); add('P3', 'BI excess loss, D minus A', e('D')-e('A'), oM[2])
    for i, m in enumerate('ABCD'): add('P3', f'LD gap under {m}, n = 5,000 minus 500', G.loc[(m, 5000)]-G.loc[(m, 500)], oM[3+i])
    add('P3', 'Package minus our edge step', BA.loc[5000]['P.P']-BA.loc[5000]['P.T'], oA[(5000, 'P.P - P.T')]); T = holm(pd.DataFrame(T)); T['grade'] = np.where((T.p_holm < .05) & (T.lo > 0), 'Supported', np.where(T.p_holm < .05, 'Partly', 'Not supported')); T.to_csv(O+'tests_P.csv', index=False)
    C = []
    for d, q in ((S, Q), (A, QA), (H, QH)):
        for k, g in d.groupby(['design', 'n', 'mech', 'rate', 'method']): w = q[(q[['design', 'n', 'mech', 'rate', 'method']] == list(k)).all(axis=1)]; C.append(dict(zip(('design', 'n', 'mech', 'rate', 'method'), k), graphs=len(w), brier_se=w.brier.std()/len(w)**.5, shd=w.shd.mean(), fp=w.fp.mean(), fn=w.fn.mean(), hfp100=w.hfp.mean()*100, cc=w.cc.mean(), fail=w.fail.sum(), **AC.metrics(g.conf, g.y)))
    C = pd.DataFrame(C); C.to_csv(O+'cells.csv', index=False); R = []
    for n in (500, 1500, 5000):
        for x, y in (('P.P', 'P.P0'), ('P.P', 'P.Pw'), ('P.P', 'P.Pw-n'), ('P.Pw-n', 'P.Pw'), ('P.Pw', 'P.Pw-cap'), ('P.P', 'W.Pw'), ('P.Pw', 'W.Pw'), ('P.P', 'P.T'), ('P.T0', 'P.T'), ('P.Tc', 'P.T'), ('P.Pw', 'P.T'), ('P.Pw-cap', 'P.T')): R.append(dict(n=n, contrast=f'{x} - {y}', **eff(BA.loc[n][x]-BA.loc[n][y], f'ab{n}{x}{y}')))
    R = pd.DataFrame(R); R.to_csv(O+'ablation_effects.csv', index=False)
    BH = QH.set_index(K+['method']).brier.unstack(); E = []
    for src in (B, BH):
        for k, q in src.groupby(level=[0, 1, 2, 3]):
            for x, y in PAIRS: E.append(dict(zip(('design', 'n', 'mech', 'rate'), k), contrast=f'{x} - {y}', **eff(q[x]-q[y], f'{k}{x}{y}')))
    E = pd.DataFrame(E); E.to_csv(O+'effects.csv', index=False)
    tr = rd('results/official/parts/main_*.pkl'); D = []; N = pd.concat([S, H])
    for m in AC.MM:
        F = AC.maps(tr[tr.method == m]); g = N[N.method == m].copy(); g['key'] = np.where(g.design == 'BASE', 'New seeds, structure '+g.mech+', n = '+g.n.map('{:,}'.format), g.design)
        for k, q in g.groupby('key'):
            r = ll(F['raw'](q), q.y.values); c = F['both-clipped'](q); x = pd.DataFrame(dict(rep=q.rep, d=r-ll(c, q.y.values))).groupby('rep').d.mean(); s = q.conf >= .5; t = c >= .5; D.append(dict(group=k, method=m, **eff(x, f'cal{k}{m}'), gap_raw=(q.conf-q.y)[s].mean(), gap_cal=(c-q.y)[t].mean(), ece_raw=AC.ece(q.conf.values, q.y.values), ece_cal=AC.ece(c, q.y.values)))
    D = pd.DataFrame(D); D.to_csv(O+'calibration.csv', index=False)
    U = rd(O+'parts/boots_*.pkl'); U['sq'] = (U.conf-U.y)**2; v = U.groupby(['method', 'rep', 'to', 'frm']).conf.agg(['mean', 'std']); b1 = U.groupby(['method', 'rep', 'set']).sq.mean().groupby('method').mean(); b5 = ((v['mean']-U.groupby(['method', 'rep', 'to', 'frm']).y.first())**2).groupby('method').mean(); sel = U.assign(s=U.conf >= .5).groupby(['method', 'rep', 'to', 'frm']).s.mean()
    X = pd.DataFrame(dict(brier_100=b1, brier_500=b5, sd_mid=v[v['mean'].between(.2, .8)]['std'].groupby('method').mean(), sd_max=v['std'].groupby('method').max(), flip=((sel > 0) & (sel < 1)).groupby('method').mean())); X.to_csv(O+'bootstrap_number.csv')
    pd.set_option('display.width', 230, 'display.max_rows', 300, 'display.max_columns', 30); P = lambda t: print(t.round(4).to_string(), '\n'); P(T); P(C.pivot_table(index=['design', 'mech', 'n'], columns='method', values='brier')); P(C.pivot_table(index=['design', 'mech', 'n'], columns='method', values='gap')); P(R.drop(columns=['N', 'dz'])); P(E[E.design != 'BASE'].drop(columns=['N', 'dz'])); P(D[['group', 'method', 'mean', 'lo', 'hi', 'gap_raw', 'gap_cal', 'ece_raw', 'ece_cal']]); P(X)
    if os.path.exists(O+'pkgmi.pkl'):
        z = pd.read_pickle(O+'pkgmi.pkl'); z['b'] = (z.conf-z.y)**2; w = z.groupby(['mech', 'rep', 'method']).b.mean().unstack(); z = [dict(mech=m, contrast=f'{x} - {y}', mean_a=q[x].mean(), mean_b=q[y].mean(), **eff(q[x]-q[y], f'pk{m}{x}{y}')) for m, q in w.groupby(level=0) for x, y in (('ours, 1 draw', 'package, 5 draws'), ('package, 5 draws', 'full'))]; z = pd.DataFrame(z); z.to_csv(O+'package_imputation.csv', index=False); P(z)
if __name__ == '__main__': partA() if sys.argv[1] == 'A' else partB()
