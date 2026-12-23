"""report/paper.md -> Data Mining and Knowledge Discovery version in report/dmkd/ (author-year citations, separate Online Resource 1)."""
import re, subprocess, sys
X = open('report/paper.md', encoding='utf8').read(); TITLE = re.match(r'# (.+)', X)[1]
d = lambda s: ' https://doi.org/'+s
# key: start of the numbered entry -> (short names, year, full entry)
R = {'Shimizu S, Hoyer': ('Shimizu et al.', '2006', 'Shimizu S, Hoyer PO, Hyvärinen A, Kerminen A (2006) A linear non-Gaussian acyclic model for causal discovery. Journal of Machine Learning Research 7:2003–2030'),
'Shimizu S, Inazumi': ('Shimizu et al.', '2011', 'Shimizu S, Inazumi T, Sogawa Y, Hyvärinen A, Kawahara Y, Washio T, Hoyer PO, Bollen K (2011) DirectLiNGAM: a direct method for learning a linear non-Gaussian structural equation model. Journal of Machine Learning Research 12:1225–1248'),
'Rubin': ('Rubin', '1976', 'Rubin DB (1976) Inference and missing data. Biometrika 63(3):581–592.'+d('10.1093/biomet/63.3.581')),
'Mohan': ('Mohan and Pearl', '2021', 'Mohan K, Pearl J (2021) Graphical models for processing missing data. Journal of the American Statistical Association 116(534):1023–1037.'+d('10.1080/01621459.2021.1874961')),
'Strobl': ('Strobl et al.', '2018', 'Strobl EV, Visweswaran S, Spirtes PL (2018) Fast causal inference with non-random missingness by test-wise deletion. International Journal of Data Science and Analytics 6(1):47–62.'+d('10.1007/s41060-017-0094-6')),
'Tu R': ('Tu et al.', '2019', 'Tu R, Zhang C, Ackermann P, Mohan K, Kjellström H, Zhang K (2019) Causal discovery in the presence of missing data. In: Proceedings of the 22nd International Conference on Artificial Intelligence and Statistics. PMLR 89, pp 1762–1770'),
'Witte': ('Witte et al.', '2022', 'Witte J, Foraita R, Didelez V (2022) Multiple imputation and test-wise deletion for causal discovery with incomplete cohort data. Statistics in Medicine 41(23):4716–4743.'+d('10.1002/sim.9535')),
'Gao': ('Gao et al.', '2022', 'Gao E, Ng I, Gong M, Shen L, Huang W, Liu T, Zhang K, Bondell H (2022) MissDAG: causal discovery in the presence of missing data with continuous additive noise models. In: Advances in Neural Information Processing Systems 35, pp 5024–5038.'+d('10.52202/068431-0363')),
'Qiao': ('Qiao et al.', '2024', 'Qiao J, Chen Z, Yu J, Cai R, Hao Z (2024) Identification of causal structure in the presence of missing data with additive noise model. Proceedings of the AAAI Conference on Artificial Intelligence 38(18):20516–20523.'+d('10.1609/aaai.v38i18.30036')),
'Ceriscioli M, Shimizu S, Mohan': ('Ceriscioli et al.', '2026a', 'Ceriscioli M, Shimizu S, Mohan K (2026a) Discovering linear non-Gaussian models for all categories of missing data (student abstract). Proceedings of the AAAI Conference on Artificial Intelligence 40(48):41151–41153.'+d('10.1609/aaai.v40i48.42195')),
'Ceriscioli M, Shimizu S, Gupta': ('Ceriscioli et al.', '2026b', 'Ceriscioli M, Shimizu S, Gupta M, Mohan K (2026b) Generalizing identifiability results in causal discovery from complete data to missing data settings. arXiv preprint arXiv:2610.19211. https://arxiv.org/abs/2610.19211'),
'Friedman': ('Friedman et al.', '1999', 'Friedman N, Goldszmidt M, Wyner A (1999) Data analysis with Bayesian networks: a bootstrap approach. In: Proceedings of the 15th Conference on Uncertainty in Artificial Intelligence. https://arxiv.org/abs/1301.6695'),
'Komatsu': ('Komatsu et al.', '2009', 'Komatsu Y, Shimizu S, Shimodaira H (2009) Computing p-values of LiNGAM outputs via multiscale bootstrap. arXiv preprint arXiv:0909.2904. https://arxiv.org/abs/0909.2904'),
'Kummerfeld': ('Kummerfeld and Rix', '2019', 'Kummerfeld E, Rix A (2019) Simulations evaluating resampling methods for causal discovery: ensemble performance and calibration. In: 2019 IEEE International Conference on Bioinformatics and Biomedicine (BIBM), pp 2586–2593.'+d('10.1109/bibm47256.2019.8983327')),
'Banerjee': ('Banerjee et al.', '2025', 'Banerjee R, Andrews B, Kummerfeld E (2025) An extensive simulation study evaluating the interaction of resampling techniques across multiple causal discovery contexts. arXiv preprint arXiv:2503.15436. https://arxiv.org/abs/2503.15436'),
'Jabbari': ('Jabbari et al.', '2017', 'Jabbari F, Pakdaman Naeini M, Cooper GF (2017) Obtaining accurate probabilistic causal inference by post-processing calibration. arXiv preprint arXiv:1712.08626. https://arxiv.org/abs/1712.08626'),
'Lorch': ('Lorch et al.', '2022', 'Lorch L, Sussex S, Rothfuss J, Krause A, Schölkopf B (2022) Amortized inference for causal structure learning. In: Advances in Neural Information Processing Systems 35, pp 13104–13118.'+d('10.52202/068431-0952')),
'Robinson': ('Robinson and Lall', '2026', 'Robinson TS, Lall R (2026) PAIR-CI: calibrated conditional independence testing for causal discovery with incomplete data. arXiv preprint arXiv:2605.04838. https://arxiv.org/abs/2605.04838'),
'Ikeuchi': ('Ikeuchi et al.', '2023', 'Ikeuchi T, Ide M, Zeng Y, Maeda TN, Shimizu S (2023) Python package for causal discovery based on LiNGAM. Journal of Machine Learning Research 24(14):1–8'),
'van Buuren': ('van Buuren and Groothuis-Oudshoorn', '2011', 'van Buuren S, Groothuis-Oudshoorn K (2011) mice: multivariate imputation by chained equations in R. Journal of Statistical Software 45(3):1–67.'+d('10.18637/jss.v045.i03')),
'Hyvärinen': ('Hyvärinen and Smith', '2013', 'Hyvärinen A, Smith SM (2013) Pairwise likelihood ratios for estimation of non-Gaussian structural equation models. Journal of Machine Learning Research 14:111–152'),
'Brier': ('Brier', '1950', 'Brier GW (1950) Verification of forecasts expressed in terms of probability. Monthly Weather Review 78(1):1–3'),
'Guo': ('Guo et al.', '2017', 'Guo C, Pleiss G, Sun Y, Weinberger KQ (2017) On calibration of modern neural networks. In: Proceedings of the 34th International Conference on Machine Learning. PMLR 70, pp 1321–1330'),
'Zadrozny': ('Zadrozny and Elkan', '2002', 'Zadrozny B, Elkan C (2002) Transforming classifier scores into accurate multiclass probability estimates. In: Proceedings of the 8th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining, pp 694–699.'+d('10.1145/775047.775151')),
'Niculescu': ('Niculescu-Mizil and Caruana', '2005', 'Niculescu-Mizil A, Caruana R (2005) Predicting good probabilities with supervised learning. In: Proceedings of the 22nd International Conference on Machine Learning, pp 625–632.'+d('10.1145/1102351.1102430')),
'Zanga': ('Zanga et al.', '2023', 'Zanga A, Bernasconi A, Lucas PJF, Pijnenborg H, Reijnen C, Scutari M, Stella F (2023) The impact of missing data on causal discovery: a multicentric clinical study. arXiv preprint arXiv:2305.10050. https://arxiv.org/abs/2305.10050'),
'Debeire': ('Debeire et al.', '2024', 'Debeire K, Runge J, Gerhardus A, Eyring V (2024) Bootstrap aggregation and confidence measures to improve time series causal discovery. In: Proceedings of the Third Conference on Causal Learning and Reasoning. PMLR 236, pp 979–1007'),
'Prakash': ('Prakash et al.', '2026', 'Prakash S, Xia F, Erosheva EA (2026) Statistical inference for bivariate functional causal discovery. arXiv preprint arXiv:2609.16562. https://arxiv.org/abs/2609.16562'),
'Hirano': ('Hirano et al.', '2003', 'Hirano K, Imbens GW, Ridder G (2003) Efficient estimation of average treatment effects using the estimated propensity score. Econometrica 71(4):1161–1189.'+d('10.1111/1468-0262.00442')),
'Tabassum': ('Tabassum et al.', '2026', 'Tabassum T, Zaman S, Khan MM et al (2026) Clinical and epidemiological characteristics of the 2025 dengue outbreak in Bangladesh. PLOS Neglected Tropical Diseases 20(8):e0014661.'+d('10.1371/journal.pntd.0014661')),
'Nirob': ('Nirob et al.', '2025', 'Nirob MAS, Siam AKMFK, Bishshash P, Assaduzzaman M, Haque MA, Mahmud A (2025) A comprehensive hematological dataset for dengue incidence in Bangladesh. Data in Brief 60:111664.'+d('10.1016/j.dib.2025.111664'))}
main, rest = X.split('## References'); refs, sup = rest.split('## Supplementary Materials')
num = {}
for n, t in re.findall(r'(?m)^(\d+)\. (.+)$', refs): k = [k for k in R if t.startswith(k)]; assert len(k) == 1, t; num[n] = R[k[0]]
assert len(num) == len(R) == 31
def cite(s):
    for n, (a, y, _) in num.items(): s = s.replace(f'{a} [{n}]', f'{a} ({y})')
    s = re.sub(r'\b([Ii]n|of) \[(\d+)\]', lambda m: f'{m[1]} {num[m[2]][0]} ({num[m[2]][1]})', s)
    def g(m):
        o = []
        for a, y, _ in sorted((num[i] for i in m[1].split(',')), key=lambda v: (v[0], v[1])): o.append(y if o and prev == a else f'{a} {y}'); prev = a
        return '('+'; '.join(o).replace('; 2011', ', 2011')+')'
    s = re.sub(r'\[(\d+(?:,\d+)*)\]', g, s); assert not re.search(r'\[\d', s); return s
heads = lambda s: re.sub(r'(?m)^(## \d+)\. ', r'\1 ', s)
main = heads(cite(main)); sup = cite(sup)
ABS = '''Causal discovery results are often reported with bootstrap edge frequencies, which readers take for probabilities. We ask whether this is justified when values are missing not at random. We simulated 3,200 datasets from linear non-Gaussian acyclic models under four missingness mechanisms and compared listwise deletion, imputation and a missingness-aware estimator on the calibration of edge confidence. Four extensions, with predictions written before their data were generated, varied the missingness, the model assumptions and the components of the missingness-aware estimator, and tested recalibration under unseen conditions. After deletion, overconfidence grew with sample size under all four structures, by 8 to 16 percentage points between 500 and 5,000 rows. Imputation came close to complete data when the causes of missingness were recorded, and lost three to four times as much accuracy when the cause was unrecorded or only partly recorded. With 70% missing values the missingness-aware estimator was best. Its weakness in large samples came mainly from edge selection, partly because the software's weights omit indicators used to select rows; correcting them helped. Recalibration that knew the sample size improved confidence under most new conditions, but did harm with Gaussian disturbances or nonlinear relations and did not repair hidden confounding. Main findings held on new graphs. In 488 Bangladeshi dengue patients, edges changed with the method, the hospital and the assumption about the missing values. Bootstrap edge confidence should not be read as a probability when data are missing, and recording why values are missing can help more than changing method.'''
assert 150 <= len(ABS.split()) <= 250, len(ABS.split()); print('abstract words', len(ABS.split()))
a, b = main.index('## Abstract'), main.index('## 1 Introduction')
main = main[:a]+'## Abstract\n\n'+ABS+'\n\n**Keywords:** Causal discovery; LiNGAM; Calibration; Missing not at random; Bootstrap; Benchmark\n\n'+main[b:]
def once(s, x, y): assert s.count(x) == 1, (s.count(x), x); return s.replace(x, y)
main = once(main, '[Author name, affiliation and corresponding address to be added]', 'Sarwar Islam\n\nDepartment of Information and Communication Technology, Comilla University, Cumilla, Bangladesh\n\nCorresponding author: Sarwar Islam, [e-mail address]')
main = once(main, 'It does not validate them.', 'It does not validate them. Tables and figures whose numbers begin with S are in Online Resource 1.')
main = main.replace('(Supplementary Note 1)', '(Online Resource 1, Supplementary Note 1)')
main = once(main, '\n## 5 Simulation Design', '\n### 4.6 Use of an AI assistant\n\nA large language model (Claude, Anthropic) was used throughout this study, not only for language editing. Under the direction of the author it wrote the simulation and analysis code, ran the analyses, searched the literature and drafted the text. All numbers come from executed code, and the figures were drawn by that code from the result files; no image was made by generative AI. The author takes responsibility for the content.\n\n## 5 Simulation Design')
main = once(main, '## Declarations', '## Statements and Declarations'); main = re.sub(r'\*\*Use of AI\.\*\*.*\n\n', '**Use of AI.** See Section 4.6.\n\n', main)
main = once(main, '**Data availability.**', '**Data availability.** No new patient data were collected.')
main = once(main, '10.17632/6fsrsk3mb8.2', 'https://doi.org/10.17632/6fsrsk3mb8.2').replace('(10.1371/journal.pntd.0014661)', '(https://doi.org/10.1371/journal.pntd.0014661)')
E = sorted((v[2] for v in R.values()), key=lambda s: s.replace('ä', 'a').replace('Shimizu S, Mohan K (2026a)', 'A').lower())
main = main.rstrip()+'\n\n## References\n\n'+'\n\n'.join(E)+'\n\n## Supplementary Information\n\n**Online Resource 1.** Supplementary note on a rejected dataset, and supplementary tables and figures for the main study, the four extensions, the calibration study and the dengue application (DOCX).\n'
sup = f'# Online Resource 1\n\n**Article:** {TITLE}\n\n**Journal:** Data Mining and Knowledge Discovery\n\n**Author:** Sarwar Islam, Department of Information and Communication Technology, Comilla University, Cumilla, Bangladesh, [e-mail address]\n\nTable and figure numbers without S, and section numbers, refer to the article.\n'+sup.rstrip()+'\n\n## Reference\n\n'+R['Nirob'][2]+'\n'
for s, f in ((main, 'manuscript'), (sup, 'online_resource_1')):
    open(f'report/dmkd/{f}.md', 'w', encoding='utf8').write(s); subprocess.run([sys.executable, 'code/build_docx.py', f'report/dmkd/{f}.md', f'report/dmkd/{f}.docx', '--journal'], check=True)
for w in ('Table ', 'Figure '):      # the journal wants tables and figures cited in consecutive order
    seen = []
    for l in main.split('\n'):
        if not l.startswith(('**Table', '![')): seen += [m for m in re.findall(w+r'(\d+)', l) if m not in seen]
    print(w, seen); assert seen == [str(i+1) for i in range(len(seen))], 'not in order'
body = lambda s: sorted(re.findall(r'(?m)^\|.*$', s)); assert body(main)+body(sup) and sorted(body(main)+body(sup)) == body(X); print('tables identical to paper.md')
