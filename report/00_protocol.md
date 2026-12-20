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
