# Reports on the audit experiments (20 December 2026)

Predictions: Amendment 4 of `report/00_protocol.md`. Raw output: `results/audit/parts/`. Run log: `results/audit/run_log.txt` (31 cells, 8 hours 8 minutes on 14 processes).

## A1. Structure of MNAR
- **Why.** In the main study the causes of the gaps were in the imputation model, which could favour imputation.
- **Changed.** What drives the gaps: A others, B itself, C an unrecorded variable, D itself and another.
- **Fixed.** 200 graphs, disturbances, bootstrap rows, 30% missing, spread of the logit. Smaller samples are nested.
- **Run.** `python code/audit_sim.py run`, then `python code/audit_analyze.py`.
- **Results.** Excess loss of MI at n = 5,000: A 0.003, B 0.002, C 0.010, D 0.013. Adding the unrecorded variable in C cut the loss from 0.017 to 0.008. The overconfidence of LD grew by 8 to 16 points under all four.
- **Does not show.** Why B is mild (an argument is given, not a test); behaviour in other model classes.
- **Predictions.** M1 supported for C and D, **not for B**. M2 supported four times.

## A2. Severity
- **Why.** The paper gave advice from 15% and 30% missing only.
- **Changed.** Missing rate: 10%, 50%, 70%. **Fixed.** 100 graphs, n = 1,500, structures A to D.
- **Run.** Same commands as A1.
- **Results.** Imputation lost its lead at 50% and was worse than m-LiNGAM at 70% under every structure. Up to 12% of bootstrap fits of LD and m-LiNGAM failed at 70%. No other cell had a failure.
- **Does not show.** Results at other sample sizes. **Predictions.** None; exploratory. It contradicts the earlier advice to prefer imputation in general.

## A3. Component study
- **Why.** Two implementations disagreed and the paper guessed at the cause.
- **Changed.** Ordering step, edge step, truncation of weights, bootstrap against half-samples. **Fixed.** 100 graphs, structure A, 30%, bootstrap rows.
- **Run.** Same commands as A1; weights-only contrast in `code/audit_cal_summary.py`.
- **Results.** At n = 5,000 the loss was 0.024 for the package, 0.014 with our edge step, 0.009 with both steps ours. The weighted order alone gave no supported gain.
- **Does not show.** What would happen if weights were added inside the package's own edge step.
- **Predictions.** M3 supported for the edge step and for both steps, **not for the ordering step**. The guess in the earlier draft was wrong.

## A4. Other disturbances and graphs
- **Why.** Only strongly non-Gaussian noise and sparse small graphs had been used.
- **Changed.** One at a time: Gaussian, Student t(5), denser graphs, 20 variables. **Fixed.** Structure A, n = 1,500, 30%.
- **Run.** Same commands as A1.
- **Results.** MI had the lowest mean loss of the practical methods in all four. With Gaussian noise even full data were overconfident by 11 points.
- **Does not show.** Combinations, nonlinear relations, other structures in these settings. **Predictions.** None; exploratory.

## Calibration study
- **Why.** The earlier comparison mixed the effect of context with the form of the calibrator.
- **Changed.** Context given to one common form. **Fixed.** Training data (main study). Choice on held-out graphs, evaluation on datasets never used before.
- **Run.** `python code/audit_cal.py`, then `python code/audit_cal_summary.py`.
- **Results.** Sample size helped; the missing share did not. Clipping to the training range prevented overcorrection. Recalibration helped in 10 of 14 conditions for all methods and did harm with Gaussian noise (LD, MI) and with 50% to 70% missing (LD).
- **Does not show.** That a calibrator from simulation is right for any real dataset.
- **Original hypothesis.** H4 stands for its pre-specified tests, but the reason given for it (missingness covariates) is not supported.

## Dengue sensitivity
- **Why.** MNAR was the topic, yet it was not varied in the application.
- **Changed.** Imputed ALT shifted by -1 to +1 SD; one hospital left out; HCT or Hb left out. **Fixed.** Cleaning rules, 500 bootstrap samples.
- **Run.** `python code/audit_dengue.py`.
- **Results.** Edges with ALT depend on the shift. Age to Hb falls to 0.19 to 0.26 without DMC. The highest value for an impossible edge is 0.27 (earlier text: 0.17).
- **Does not show.** Which graph is true. **Predictions.** None; exploratory. The earlier statement that two edges were stable was weakened.

## Change log
- No earlier result file was changed. The state before the audit is in `archive/2026-12-20_before_master_audit/`.
- Seeds of earlier runs are unchanged. New seeds are in `code/audit_sim.py`.
- `code/figures.py`: two labels renamed. `code/assemble.py`: new tables, automatic numbering, grades. `code/build_docx.py`: column widths.
- The preliminary calibration run, made before the simulations ended, is kept in `archive/2026-12-20_old_files/results/audit/cal_prelim/`.
- "Supported" now also needs an interval that excludes zero. This changed H3 (second part) and three R2 tests to "partly supported".

## Change log, 20 December 2026: version for Data Mining and Knowledge Discovery
- All 28 references compared with Crossref, arXiv, JMLR or PMLR records. Corrected: author list of Tu et al. 2019; published versions and pages added for Kummerfeld and Rix 2019, Lorch et al. 2022 and Guo et al. 2017.
- The full text of arXiv:2610.19211 was searched: it contains no bootstrap, confidence or calibration results. Its algorithm weights the ordering step, which the package does not. Both facts were added to the paper.
- Two tables changed place so that tables are cited in order. No result was changed.
- `code/make_dmkd.py` builds `report/dmkd/` from `report/paper.md`. Earlier files are in `archive/2026-12-20_before_dmkd/`.

## Third extension
See `audit/C_EXPERIMENT_REPORT.md` and `audit/G_CHANGE_LOG.md`.

## Fourth extension
See the last sections of `audit/C_EXPERIMENT_REPORT.md` and `audit/G_CHANGE_LOG.md`.
