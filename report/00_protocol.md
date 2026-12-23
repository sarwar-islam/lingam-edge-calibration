# Study protocol (written before any simulation result was seen)

## 1. Problem
LiNGAM edges are usually reported with a bootstrap frequency ("edge X->Y: 0.92"). Readers treat it as the
probability that the edge is real. With values missing not at random (MNAR) and finite n, is that reading valid,
does missingness-aware estimation (m-LiNGAM) repair it, and can post-hoc recalibration repair what is left?

## 2. Gap
Calibration of resampled edge frequencies has been studied for GES/fGES/BOSS/RFCI on complete data. Missing-data causal
discovery (MVPC, MissDAG, m-LiNGAM) has been judged on graph error, not on confidence. No study located by our (non-systematic)
search covers LiNGAM edge-confidence calibration under MNAR.

## 3. Hypotheses (Holm-corrected, alpha = 0.05, unit = simulated dataset)
- H1 Under MNAR, listwise deletion (LD) and imputation (MI) have higher Brier loss than the same method on full data.
- H2 Under MNAR, m-LiNGAM has lower Brier loss than LD.
- H3 Under MNAR, the LD excess Brier loss over full data persists from n=200 to n=5000, while the m-LiNGAM excess shrinks to a smaller value than LD at n=5000.
- H4 Post-hoc recalibration lowers ECE on held-out graphs; adding missingness covariates lowers log loss further than a score-only calibrator.
- H5 Under self-masking (violates m-LiNGAM assumption), the advantage of m-LiNGAM over LD is smaller than under non-self-masking MNAR.

## 4. Design
Factorial simulation. Data: Erdos-Renyi DAG, p=6, expected degree 2, |b| in U[0.5,1.5] with random sign, Laplace noise.
Factors: n in {200,500,1500,5000}; mechanism in {MCAR, MAR, MNAR, SELF}; per-variable missing rate in {0.15,0.30}.
Three of six variables partially observed. Logistic missingness; MAR parents are fully observed variables; MNAR parents are other
partially observed variables; SELF uses the variable itself.
Methods: FULL (no missing data; reference), LD, MI (bootstrap then stochastic chained-equation imputation), MLINGAM (estimated weights),
MLINGAM-O (true weights; isolates the cost of estimating weights).
Confidence: share of B=100 bootstrap samples in which the directed edge is selected (BIC-type t threshold sqrt(log n_eff)).
Sensitivity: fixed |b|>0.1 rule.

## 5. Sample design
Replicates are independent random graphs: 100 per cell (32 cells, 3200 datasets). Methods within a cell share the same dataset, so contrasts are paired.

## 6. Outcomes
Primary: Brier loss over the 30 ordered pairs. Secondary: ECE (10 equal-width bins), overconfidence gap among edges with confidence >= 0.5
(mean confidence minus share correct), SHD at 0.5. Pooled metrics get 95% CIs by resampling graphs.

## 7. Tests
Paired one-sided Wilcoxon signed-rank tests on per-dataset Brier loss, Holm-adjusted; graph-level bootstrap CIs.
Recalibration is trained and tested on disjoint graphs.

## 8. Application
Jamalpur dengue haematology data (10.17632/6fsrsk3mb8.2). True graph unknown, so edges are exploratory; only domain checks are possible.

## Amendment 1 (19 Dec 2026): change of application dataset
Made after the data-quality audit and descriptive vetting, before any causal model was fitted to either dengue file and before benchmark results were examined.
- Reason: the Jamalpur file has no missing values and fails basic blood-count identities (Hb-HCT Spearman 0.09). It is kept only as a data-quality warning example; no causal model is fitted to it.
- New application: Bangladesh 2025 outbreak, Tabassum et al. 2026, S1 File of 10.1371/journal.pntd.0014661 (590 adults, four hospitals).
- Variables (6, as in the benchmark): age, Hb, HCT, log WBC, log platelets, log ALT. AST is left out (76% missing overall, 100% at two sites).
- Exclusions: exact duplicate rows; Delta hospital (ALT 99% missing, so inverse-probability weighting has no positivity; Hb-HCT also weak); missing age. WBC above 100,000/uL set to missing as a probable entry error.
- Site differences: variables are centred within site.
- Methods: LD, MI, MLINGAM, plus MI+ and MLINGAM+ which add severity and site as auxiliary predictors of missingness. B = 500.
- Recalibration: isotonic maps trained on a matched simulation (same n and missing rates, noise resampled from the real variables, |b| in U[0.1,1.0], half the graphs with self-masking of ALT).
- Negative control: nothing in the blood can cause age, so the five edges into Age are known to be false. Their confidence measures false certainty on real data.
- Sensitivity: drop rows with HCT/Hb outside 2.2-4; use only the two sites with Hb-HCT correlation above 0.75 (DMC, CMC).

## Amendment 2 (19 Dec 2026): robustness and out-of-grid calibration
Written after the main results were known and before any dataset below was generated. New random seeds throughout.
- **Part A, robustness.** MNAR, 30% missing in three variables, n in {500, 1500, 5000}, 100 graphs per cell, B = 100, methods FULL, LD, MI, MLINGAM.
  Four scenarios, each changing one thing: BASE (same as main study, fresh graphs); P12 (12 variables, expected degree 2);
  WEAK (disturbances closer to normal: generalised normal, shape 1.5); CONF (one hidden Laplace confounder acting on two observed variables, |coef| in U[0.5,1.0]).
  A "real" edge is always a direct edge between observed variables in the generating graph.
- **Part B, unseen conditions.** Base design with n in {800, 3000, 10000} and missing rate 22%, none of which were used to train the calibrators; MAR and MNAR, 100 graphs per cell.
- **Calibrators** are trained once on all main-study data (n in {200,500,1500,5000}) and applied unchanged to Parts A and B.
- **Predictions (Holm-adjusted together, alpha = 0.05, unit = dataset):**
  - R1 In each scenario, MLINGAM has higher Brier loss than LD at n = 500 (confirms the exploratory reversal).
  - R2 In each scenario, MLINGAM has lower Brier loss than LD at n = 5000.
  - R3 In each scenario, LD overconfidence (mean of confidence minus truth over selected edges, per dataset) is larger at n = 5000 than at n = 500.
  - R4 In Part B, the missingness-aware calibrator has lower log loss than the score-only isotonic calibrator (LD, MI, MLINGAM).
  - R5 In P12, WEAK and CONF, the missingness-aware calibrator still has lower log loss than raw confidence (LD, MI, MLINGAM).
- Failures of any prediction will be reported as such.

## Amendment 3 (19 Dec 2026): rerun with the published m-LiNGAM implementation
Written before the rerun was started.
- **Reason.** After the report was drafted we found that m-LiNGAM is publicly available as `mLiNGAM` in the `lingam` package (v1.13.0, already installed for this study). The main study used our own reimplementation. The two differ: the package estimates the causal order from pairwise complete rows without weights, selects parents of missingness by L1 logistic regression with BIC, does not truncate weights, uses for each regression all rows complete in the variables it needs, and prunes edges with an adaptive lasso.
- **What was already known.** A pilot (MNAR, 30%, n = 500, 1500, 5000; 42 new graphs each; 20 bootstrap samples) gave mean Brier loss 0.026, 0.024, 0.022 for the package against 0.059, 0.021, 0.007 for our version and 0.043, 0.021, 0.027 for our LD. So the claim that m-LiNGAM is worse than deletion in small samples was expected to fail for the package.
- **Design.** All 3,200 main-study and 1,800 Amendment 2 datasets are regenerated from the same seeds. FULL, LD, MI and MLINGAM are all run through the package's `mLiNGAM` class with default settings, so that only the handling of missing data differs (full data; complete rows; imputed data; incomplete data). An edge is selected when its coefficient survives the package's own pruning; |b| > 0.1 is the sensitivity rule. B = 100; bootstrap rows are shared by the methods. Failed fits are counted and excluded from the frequency.
- **Status.** The package results become the primary results, whichever way they turn out. Results from our reimplementation are kept and reported as a secondary variant. Original predictions are not reworded.
- **Tests.** The 11 tests of H1-H5 and the 24 tests of R1-R5 are repeated unchanged, each family Holm-adjusted. In addition, two-sided contrasts LD - MLINGAM and MI - MLINGAM under MNAR at each n (8 tests, Holm-adjusted).
- **Calibrators** are retrained on the package results with the same folds.
- **Application.** LD, MI, MI+ and MLINGAM with 500 bootstrap samples and a new matched simulation of 400 graphs. There is no m-LiNGAM+ because the package does not accept auxiliary variables for the missingness model.
- **Technical.** scikit-learn 1.10 needed a compatibility patch (boolean target, one extra return value). On complete data the package's ordering step was replaced by a vectorised version with identical coefficients in 600 of 600 checks.

## Amendment 4 (20 Dec 2026): audit experiments
Written after all earlier results were known and before any dataset below was used for a result (only run time, missing rates and code equality were checked).
- **Why.** An audit asked (i) whether the ranking of imputation depends on the MNAR structure, (ii) why two implementations of m-LiNGAM disagree, (iii) whether calibration survives a change of mechanism.
- **Structure experiment.** Base design, 30% missing, n = 500, 1500, 5000, 200 new graphs. Mechanisms: A, gaps depend on the other two incomplete variables (main-study formula); B, on the variable itself; C, on one unrecorded variable U that is a noisy effect of two incomplete variables (U is not a confounder); D, on the variable itself and one other incomplete variable. The logit has SD of about 2.1 in each. Graphs, disturbances and bootstrap rows are shared across mechanisms, and smaller samples are nested in larger ones, so contrasts across mechanisms and n are paired. In C, MI+U adds U to the imputation model and shows what is lost by not recording U.
- **Severity.** n = 1500, rates 10%, 50%, 70%, mechanisms A to D, 100 graphs.
- **Ablation.** Mechanism A, 30%, the first 100 of the same graphs and the same bootstrap rows, n = 500, 1500, 5000. Order source (P package: pairwise-complete rows, unweighted; U complete rows, unweighted; W complete rows, weighted; T true order) crossed with edge step (P package; T ours: weighted regression on complete rows with a robust-t rule). Plus no weight truncation, our edge step for LD and MI, and half-sample subsampling instead of the bootstrap.
- **Generalisation.** Mechanism A, n = 1500, 30%: Gaussian noise, Student t(5) noise, denser graphs (expected degree 3.5), 20 variables (50 graphs; 100 otherwise). Not a full factorial; nonlinear relations are left out because they break the model class for every method, not only the missing-data step.
- **Precision.** In the main study the per-dataset difference MI minus m-LiNGAM had an SD of about 0.03 at n = 5000, so 200 graphs give a Monte Carlo standard error of about 0.002, against differences of 0.008 to 0.011.
- **Confirmatory predictions** (one-sided Wilcoxon on paired per-dataset values, Holm-adjusted over 10 tests; "supported" requires adjusted p < 0.05 AND a 95% bootstrap interval for the mean difference that excludes zero, which is stricter than before):
  - M1 (3 tests) At n = 5000 the excess Brier loss of MI over full data is larger under B, C and D than under A.
  - M2 (4 tests) Under each of A to D the overconfidence of LD is larger at n = 5000 than at n = 500 (datasets with at least one selected edge at both n).
  - M3 (3 tests) At n = 5000 Brier loss falls when the package order is replaced by the weighted order with the package edge step (P.P > W.P), when the package edge step is replaced by ours with the package order (P.P > P.T), and when both are replaced (P.P > W.T).
- Everything else in this amendment is exploratory and reported as estimates with intervals. Unfavourable results are reported.
- **Calibration.** All calibrators are fitted on the main study only. The choice among strategies uses a validation split of the main study; final evaluation uses only the new datasets.

## Amendment 5 (20 Dec 2026): replication and package-level component study
Written after all results of Amendments 1 to 4 were known and before any dataset below was generated.
- **Why.** A second audit found four gaps: no result had been repeated on fresh graphs; the benefit of weights in the edge step had only been shown inside our own edge step; calibration had only been tested under single changes of the linear design; and the adequacy of 100 bootstrap samples had not been examined.
- **Replication.** The generator of Amendment 4 with graph numbers 1000 to 1099, never used before: structures A to D, 30% missing, n = 500 and 5000, 100 graphs; structure A also at n = 200. This repeats the computation with new seeds on the same computer and code. It is not an independent replication by others.
- **Package-level components.** Structure A, the same 100 new graphs and bootstrap rows, n = 500, 1500, 5000. The package code is unchanged except for its second lasso step (`LassoLarsIC`), which ignores the weights. Variants with the package order: P.P package as published; P.P0 no weights in any regression; P.Pw weights in the second lasso step, with the weights scaled to the Kish effective sample size (primary variant); P.Pw-n weights scaled to the number of rows; P.Pw-cap as P.Pw with weights truncated at the 99th percentile; P.T our weighted edge step with robust t; P.T0 the same without weights; P.Tc our weighted edge step with classical standard errors. W.Pw: our weighted order with P.Pw.
- **Harder conditions for calibration** (structure A unless stated, n = 1500, 30%, 100 graphs each): WEAKC coefficients of 0.1 to 0.5; NONLIN each parent enters through tanh; K5 five of six variables incomplete; MIXED each incomplete variable has its own mechanism, drawn from MCAR, self, other incomplete variable, observed variable; COMBO ten variables, coefficients of 0.3 to 1.0, generalised normal disturbances (shape 1.5), one hidden confounder, structure D and 40% missing at once. Calibrators are those already fitted on the main study, unchanged.
- **Bootstrap samples.** Structure A, n = 1500, the first 40 new graphs, five separate sets of 100 bootstrap samples.
- **Confirmatory predictions** (one-sided Wilcoxon on paired per-dataset values, Holm-adjusted over 12 tests; supported, partly and not supported as in Amendment 4):
  - P1 At n = 5000, P.P has higher Brier loss than P.Pw.
  - P2 At n = 5000, P.T0 has higher Brier loss than P.T.
  - P3 (10 tests) The following earlier findings hold on the new graphs: at n = 5000 under A, LD and MI have higher loss than full data; at n = 200 under A, LD has higher loss than m-LiNGAM; at n = 5000 the excess loss of MI is larger under C and D than under A; LD overconfidence is larger at n = 5000 than at n = 500 under A, B, C and D; at n = 5000, P.P has higher loss than P.T.
- Everything else is exploratory. Unfavourable results are reported.
- **Dengue.** The main analysis is repeated with Delta hospital included. Recalibrated values become a supplementary, exploratory result.
- **Addition to Amendment 5, made while its simulations were running and before any of their results were read.** The literature check found that the package offers `bootstrap_with_imputation`, which completes each bootstrap sample several times and estimates one common causal order. Our imputation uses one draw. To see whether this matters, the package function (default imputer, 5 repeats, 100 bootstrap samples, confidence = share of adjacency matrices containing the edge) is run on the first 40 new graphs under structures A and C at n = 1500 and compared with ours on the same graphs. Exploratory.

## Amendment 6 (21 Dec 2026): a corrected edge step for the package
Written after a development study and before any dataset below was generated.
- **Finding that led to this.** The package fits each regression on rows that are complete in the target, the predictors and, repeatedly, in the variables that cause their gaps (the closed set). It weights only by the indicators of the target and the predictors. Rows are thus also selected on the indicators of the other variables in the closed set, and nothing corrects for that. We found this by reading the source code.
- **Development.** Graphs 5100 to 5139, 20 bootstrap samples, structures A to D, n = 200, 500, 1500, 5000 (5000: 28 graphs). Ten variants were compared (`results/audit3/dev_*.pkl`). These graphs are not used below. The choice was made on low loss at n = 1500 and 5000 under A without a clear loss elsewhere.
- **Fixed variants.** Order and missingness model as in the package. *Minimal*: weights for every indicator in the closed set, nothing else changed. *Corrected* (primary): the same, and in addition the weights are used in the second lasso, scaled to the effective sample size, and truncated at the 99th percentile.
- **Data.** New graphs 2000 to 2149. Structure A at n = 200, 500, 1500, 5000 and structures B, C, D at n = 5000 (150 graphs); B, C, D at n = 500, and the conditions K5, MIXED and COMBO of Amendment 5 at n = 1500 (100 graphs). 100 bootstrap samples, shared by all methods: full data, LD, BI, package, minimal, corrected, corrected with the true causal order, and our own edge step with the package order.
- **Predictions, superiority** (one-sided Wilcoxon, Holm-adjusted over 4 tests, graded as before; Brier loss, structure A):
  - Q1 n = 5000: package higher than minimal.
  - Q2 n = 5000: package higher than corrected.
  - Q3 n = 1500: package higher than corrected.
  - Q4 n = 5000: LD higher than corrected.
- **Prediction, no relevant harm.** Q5: in each of five settings (A at n = 200 and 500; B, C, D at n = 5000) the upper limit of the 95% interval of corrected minus package is below 0.002.
- **Exploratory.** Share of the difference between the package and our edge step that the corrections explain; comparison with BI; the remaining cost of the estimated order; B, C, D at n = 500; the three harder conditions; the dengue data. Unfavourable results are reported.
