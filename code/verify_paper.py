"""Checks the Word tables against paper.md and the numbers quoted in the prose against the result files. Prints every mismatch."""
import re, docx, pandas as pd, numpy as np
md = open('report/paper.md', encoding='utf8').read(); cl = lambda c: re.sub(r'\*\*|`', '', c).strip(); un = lambda c: c.replace('\u2011', '-').replace('\u2212', '-').replace('\u00a0', ' ').strip(); TB = []; cur = []
for l in md.split('\n')+['']:
    if l.startswith('|'): cur.append([cl(c) for c in l.strip()[1:-1].split('|')])
    elif cur: TB.append([r for r in cur if not all(re.fullmatch('-+', c) for c in r)]); cur = []
W = [[[un(c.text) for c in r.cells] for r in t.rows] for t in docx.Document('report/paper.docx').tables]; print('tables', len(W), 'identical to paper.md:', W == TB)
A = 'results/audit/'; O = 'results/official/'; s = pd.read_csv(A+'structure_cells.csv').set_index(['design', 'n', 'mech', 'rate', 'method']); e = pd.read_csv(A+'structure_effects.csv').set_index(['design', 'n', 'mech', 'rate', 'contrast']); t = pd.read_csv(A+'tests_M.csv'); c = pd.read_csv(O+'cells.csv'); x = pd.read_csv(O+'ext_cells.csv'); g = pd.read_csv(A+'cal_groups.csv'); g = g[(g.a == 'raw') & (g.b == 'both-clipped')].assign(k=g.group.str[:2].astype(int)).set_index(['k', 'method']); ab = pd.read_csv(A+'ablation_cells.csv').set_index(['variant', 'n']); d = pd.read_csv(A+'dengue_sensitivity.csv'); bad = n = 0
def ck(name, got, said, dec=3):
    global bad, n; n += 1
    if not np.isclose(round(float(got), dec), said, atol=.51*10**-dec): bad += 1; print('MISMATCH', name, got, said)
ex = lambda m, k='MI': e.loc[('BASE', 5000, m, .3, f'{k} - FULL'), 'mean']
for m, v in zip('ACD', (.003, .010, .013)): ck('excess '+m, ex(m), v)
for k, v in (('FULL', .007), ('MI', .017), ('MI+U', .008)): ck('C '+k, s.loc[('BASE', 5000, 'C', .3, k), 'brier'], v)
for k, v in (('FULL', .007), ('LD', .009), ('MI', .010)): ck('B '+k, s.loc[('BASE', 5000, 'B', .3, k), 'brier'], v)
for i, v in zip(range(3, 7), (.16, .08, .14, .12)): ck('M2', t['mean'][i], v, 2)
for m, v in zip('BCD', (.04, .09, .08)): ck('mL gap '+m, s.loc[('BASE', 5000, m, .3, 'MLINGAM'), 'gap'], v, 2)
S7 = lambda k: [s.loc[('BASE', 1500, m, .7, k), 'brier'] for m in 'ABCD']; F7 = lambda k: [s.loc[('BASE', 1500, m, .7, k), 'hfp100'] for m in 'ABCD']
for k, lo, hi in (('MLINGAM', .043, .065), ('MI', .071, .080), ('LD', .098, .123)): ck('70 '+k, min(S7(k)), lo); ck('70 '+k, max(S7(k)), hi)
for k, lo, hi in (('MI', 17, 28), ('MLINGAM', 3, 4)): ck('false '+k, min(F7(k)), lo, 0); ck('false '+k, max(F7(k)), hi, 0)
for m in 'ABCD': n += 1; r = e.loc[('BASE', 1500, m, .5, 'MI - MLINGAM')]; bad += not (r.lo < 0 < r.hi); n += 1; bad += s.loc[('BASE', 1500, m, .1, 'MI'), 'brier']-s.loc[('BASE', 1500, m, .1, 'FULL'), 'brier'] > .0035
ck('10% worst', max(s.loc[('BASE', 1500, m, .1, k), 'brier']-s.loc[('BASE', 1500, m, .1, 'FULL'), 'brier'] for m in 'ABCD' for k in ('LD', 'MLINGAM')), .009)
ck('fail 70', s.xs(.7, level='rate').fail.max()/10000, .12, 2); n += 1; bad += s.reset_index().query('rate != .7').fail.sum() != 0
for v, y in (('P.P', .024), ('T.P', .023), ('P.T', .014), ('W.T', .009), ('LD.T', .036), ('U.T', .009)): ck(v, ab.loc[(v, 5000), 'brier'], y)
ck('P.P500', ab.loc[('P.P', 500), 'brier'], .024); ck('W.T500', ab.loc[('W.T', 500), 'brier'], .048); ck('LDT1500', ab.loc[('LD.T', 1500), 'brier'], .020); ck('UT1500', ab.loc[('U.T', 1500), 'brier'], .011)
ck('half gap', ab.loc[('LD-half', 5000), 'gap'], .09, 2); ck('boot gap', ab.loc[('LD.P', 5000), 'gap'], .10, 2)
for k, m, v in ((9, 'LD', -.046), (9, 'MI', -.031), (6, 'LD', -.008)): ck('harm', g.loc[(k, m), 'diff'], v)
pos = [(k, m) for k in (1, 2, 3, 4, 5, 7, 8, 10, 11, 13) for m in ('LD', 'MI', 'MLINGAM')]; n += 1; w = [p for p in pos if g.loc[p, 'lo'] <= 0]; bad += len(w) > 0; print('claimed gains whose interval includes zero:', w)
for k, m, v in ((13, 'LD', .04), (13, 'MI', .06), (9, 'LD', .22), (9, 'MI', .11), (6, 'MI', .08), (6, 'LD', -.09)): ck('gap after', g.loc[(k, m), 'gap_b'], v, 2)
G = s.xs('GAUSS', level='design').droplevel(['n', 'mech', 'rate']); ck('gauss', G.gap.FULL, .11, 2); ck('gauss', G.gap.LD, .23, 2); ck('gauss', G.brier.FULL, .14, 2)
q = d.set_index(['setting', 'method', 'delta', 'frm', 'to']).conf; D = lambda a, b, v: q[('delta', 'MI', v, a, b)]
for a, b, v, y in (('logALT', 'logPLT', -1, .45), ('logALT', 'logPLT', 1, .15), ('logPLT', 'logALT', -1, .43), ('logPLT', 'logALT', 1, .05), ('logWBC', 'logPLT', 0, .71), ('logALT', 'Age', 1, .27)): ck(a+b, D(a, b, v), y, 2)
H = lambda h, m, a, b: q[(f'without {h}', m, 0, a, b)]
ck('AgeHb', min(H('DMC', m, 'Age', 'Hb') for m in ('LD', 'MI', 'MLINGAM')), .19, 2); ck('AgeHb', max(H('DMC', m, 'Age', 'Hb') for m in ('LD', 'MI', 'MLINGAM')), .26, 2); ck('WBC', H('MMCH', 'MI', 'logWBC', 'logPLT'), .07, 2); ck('rev', H('CMC', 'LD', 'HCT', 'Hb'), .64, 2); ck('HbHCT', H('CMC', 'LD', 'Hb', 'HCT'), .36, 2)
h = [H(k, m, 'Hb', 'HCT') for k in ('DMC', 'CMC', 'MMCH') for m in ('MI', 'MLINGAM')]; ck('HbHCT', min(h), .69, 2); ck('HbHCT', max(h), .98, 2); ck('into age', d[d.to == 'Age'].conf.max(), .27, 2)
m = c[c.mech == 'MNAR'].groupby('method').brier.mean()
for k, v in (('FULL', .011), ('MI', .019), ('MLINGAM', .026), ('LD', .031)): ck('main '+k, m[k], v)
E = pd.read_csv(O+'ext_tests.csv'); n += 1; P = E.p_holm < .05; gr = ((P & (E.lo > 0)).sum(), (P & (E.lo <= 0)).sum(), (~P).sum()); print('first extension grades', gr); bad += tuple(map(int, gr)) != (15, 3, 6)
# third extension and second audit (results/audit2)
Q = 'results/audit2/'; p3 = pd.read_csv(Q+'tests_P.csv'); c3 = pd.read_csv(Q+'cells.csv').set_index(['design', 'mech', 'n', 'method']); z3 = lambda d, m, n, k, v='brier': c3.loc[(d, m, n, k), v]; h3 = pd.read_csv(Q+'effects_main.csv'); h3['n'] = h3.n.astype(str); h3['rate'] = h3.rate.astype(str); h3 = h3.set_index(['mech', 'contrast', 'n', 'rate']); k3 = pd.read_csv(Q+'calibration.csv').set_index(['group', 'method']); g3 = pd.read_csv(Q+'gap_ci.csv').set_index(['mech', 'n', 'method']); b3 = pd.read_csv(Q+'bootstrap_number.csv').set_index('method'); i3 = pd.read_csv(Q+'package_imputation.csv')
n += 1; bad += not (p3.grade == 'Supported').all()
for i, v in ((0, .0013), (2, .0193), (6, .0133)): ck('P', p3['mean'][i], v, 4)
ck('P1 lo', p3.lo[0], .0001, 4); ck('P1 hi', p3.hi[0], .0025, 4); ck('sixth', p3['mean'][0]/p3['mean'][11], .17, 2)
for k, v in (('P.P', .022), ('P.Pw', .021), ('P.T', .015), ('P.T0', .042), ('P.P0', .031), ('P.Tc', .017)): ck('comp '+k, z3('BASE', 'A', 5000, k), v)
for k, v in (('MI', .016), ('MI+U', .007), ('FULL', .006)): ck('new C '+k, z3('BASE', 'C', 5000, k), v)
for m in 'BCD': n += 1; bad += z3('BASE', m, 5000, 'MLINGAM') < z3('BASE', m, 5000, 'LD')
for d, m, k, v in (('NONLIN', 'A', 'FULL', .149), ('NONLIN', 'A', 'MI', .123), ('WEAKC', 'A', 'FULL', .010), ('WEAKC', 'A', 'MI', .027), ('WEAKC', 'A', 'LD', .052), ('COMBO', 'D', 'MI', .027), ('COMBO', 'D', 'MLINGAM', .026), ('COMBO', 'D', 'LD', .052)): ck(d+k, z3(d, m, 1500, k), v)
ck('nonlin gap', z3('NONLIN', 'A', 1500, 'FULL', 'gap'), .30, 2); ck('K5', z3('K5', 'A', 1500, 'MLINGAM')-z3('K5', 'A', 1500, 'FULL'), .022); ck('MIXED', z3('MIXED', 'mixed', 1500, 'MLINGAM')-z3('MIXED', 'mixed', 1500, 'FULL'), .009)
ck('H2 500+', h3.loc[('MNAR', 'LD - MLINGAM', '500+', 'both'), 'mean'], .0006, 4); ck('H2 15%', h3.loc[('MNAR', 'LD - MLINGAM', 'all', '0.15'), 'mean'], .002); ck('H2 30%', h3.loc[('MNAR', 'LD - MLINGAM', 'all', '0.3'), 'mean'], .009)
ck('gap', g3.loc[('MNAR', 5000, 'LD'), 'gap'], .061); ck('gap', g3.loc[('MNAR', 5000, 'LD'), 'lo'], .049); ck('gap', g3.loc[('MNAR', 5000, 'LD'), 'hi'], .073)
ck('harm', k3.loc[('NONLIN', 'LD'), 'mean'], -.057); ck('harm', k3.loc[('NONLIN', 'MI'), 'mean'], -.045); ck('harm', k3.loc[('WEAKC', 'MLINGAM'), 'mean'], -.012); ck('combo', k3.loc[('COMBO', 'LD'), 'gap_cal'], -.12, 2); w3 = k3[k3.index.get_level_values(0).str.startswith('New')]; ck('savings', (w3['mean'] > 0).sum(), 27, 0); ck('savings', (w3.lo > 0).sum(), 24, 0)
ck('B', (b3.brier_100-b3.brier_500).max(), .0003, 4); n += 1; bad += b3.flip.max() >= .01
for i, a, v in ((0, 'mean_a', .008), (0, 'mean_b', .019), (2, 'mean_a', .013), (2, 'mean_b', .026)): ck('pkg', i3[a][i], v)
# fourth extension (results/audit3)
Q = 'results/audit3/'; q4 = pd.read_csv(Q+'tests_Q.csv').set_index('H'); q5 = pd.read_csv(Q+'noninferiority.csv'); y3 = pd.read_csv(Q+'cells.csv').set_index(['design', 'mech', 'n', 'method']).brier; h4 = pd.read_csv(Q+'share.csv').set_index(['n', 'variant']); vb = pd.read_csv(Q+'verify_bias.csv'); vb['e'] = (vb.est-vb.true).abs(); vm = vb.groupby('weights').e.mean(); dg = pd.read_csv(Q+'dengue.csv')
for k, v in (('P', .029), ('P.min', .025), ('P.cor', .023), ('T.cor', .016)): ck('Q '+k, y3[('BASE', 'A', 5000, k)], v)
for v, a, b, c in (('P.min', .39, .28, .55), ('P.cor', .55, .41, .74)): ck('share', h4.share[(5000, v)], a, 2); ck('share lo', h4.lo[(5000, v)], b, 2); ck('share hi', h4.hi[(5000, v)], c, 2)
for k, v in (('none', .051), ('package', .033), ('complete', .023)): ck('bias '+k, vm[k], v)
ck('LD share', q4.share_pos['Q4'], .73, 2); ck('dengue change', (dg.package-dg.corrected).abs().max(), .11, 2)
n += 1; bad += list(q4.grade) != ['Supported']*3+['Partly'] or not q5.met.all()
for i in y3.index.droplevel(3).unique():
    if i[2] >= 500 and i[0] != 'COMBO': n += 1; bad += not y3[(*i, 'MI')] < y3[(*i, 'P.cor')]
for m in 'BC': n += 1; bad += not y3[('BASE', m, 5000, 'P.min')] < y3[('BASE', m, 5000, 'P.cor')]
ck('LD B', y3[('BASE', 'B', 5000, 'LD')], .011); n += 1; bad += sum(len(pd.read_pickle(f)[['rep']].drop_duplicates()) for f in __import__('glob').glob(Q+'parts/*.pkl')) != 1650
print('prose checks', n, 'mismatches', int(bad))
