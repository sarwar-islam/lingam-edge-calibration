# LiNGAM edge-confidence calibration study

Code and result tables for "Calibrating Edge Selection Confidence in Missingness-Aware LiNGAM: A Simulation Benchmark Under MNAR and Finite Samples, with a Bangladesh Dengue Application" by Sarwar Islam.

- `code/`: all scripts. `figures/`: figures of the paper.
- `results/official/`: primary result tables. `results/audit/`, `results/audit2/`, `results/audit3/`: second, third and fourth extension. `results/*.csv`: secondary variant and data audit.
- `report/00_protocol.md`: hypotheses and design, with Amendments 1 to 6. The predictions were written before each experiment but were not publicly registered.
- `REPRODUCIBILITY_GUIDE.md`: environment, steps, run times and checks. `EXPERIMENT_REPORTS.md`: what the second extension shows, and a change log.

## Setup
Python 3.12. Create a virtual environment and run `pip install -r requirements.txt`.

## Data (not included)
Download the files from their sources and place them here:
- Bangladesh 2025 dengue data: supplement S1 of doi:10.1371/journal.pntd.0014661, saved as `data/candidates/bd2025/journal.pntd.0014661.s001.xlsx`
- Jamalpur file (data audit only): doi:10.17632/6fsrsk3mb8.2, the CSV saved in `data/raw/`

## Not included
- Raw simulation output (`.pkl`, about 270 MB). The scripts regenerate it from fixed seeds.
- The manuscript text. `code/assemble.py`, `build_docx.py`, `verify_paper.py` and `make_dmkd.py` need it and are here for reference only.
- The folders `archive/` and `audit/` (working notes), which some documents mention.

## Reproduce
The primary results use `mLiNGAM` from `lingam` 1.13.0 (step 6). Steps 2 to 5 produce the secondary variant, our own implementation, reported in Section 8 of the paper.

Reproduce (Python venv in `.venv`, run from this folder):
1. `python code/test_core.py` (checks against the `lingam` package)
2. `python code/simulate.py 100 100 200` (also 500, 1500); `python code/run_block.py 5000` (resumable)
3. `python code/analyze.py "results/edges_*_100x100.pkl" results`; `python code/explore.py`
4. `python code/application_bd.py match 400`, then `real`, then `report`
5. Robustness extension (Amendment 2): `python code/extend.py run` (resumable, about 45 minutes on 14 cores), `python code/analyze_ext.py "results/ext/*.pkl" results`, `python code/explore_ext.py`
6. Official implementation (Amendment 3, primary results, all output in `results/official/`):
   - `python code/official.py sim` (resumable, one file per cell; about 11 hours on 14 cores)
   - `python code/official_app.py match 400`, then `real`, then `python code/application_bd.py report results/official`
   - `python code/analyze.py "results/official/parts/main_*.pkl" results/official`, and the same arguments for `code/explore.py`
   - `python code/analyze_ext.py "results/official/parts/ext_*.pkl" results/official "results/official/parts/main_*.pkl"`, and the same for `code/explore_ext.py`
7. Second extension (Amendment 4): `python code/audit_sim.py run` (resumable, about 8 hours), `python code/audit_analyze.py`, `python code/audit_cal.py`, `python code/audit_cal_summary.py`, `python code/audit_dengue.py`
8. Third extension (Amendment 5), output in `results/audit2/`: `python code/audit2_sim.py test`, then `run` (resumable, about 3 hours); `python code/audit2_pkgmi.py run`; `python code/audit2_dengue.py`; `python code/audit2_analyze.py A`, then `B`; checks: `python code/audit2_verify.py`, `python code/audit2_check.py`
9. Fourth extension (Amendment 6), output in `results/audit3/`: `python code/audit3_sim.py test`, `dev N GRAPHS SAMPLES`, then `run` (resumable, about 4 hours); `python code/audit3_analyze.py`; `python code/audit3_dengue.py`; checks: `python code/audit3_verify.py stats`, `steps`, `bias`
10. `python code/data_quality.py`; `python code/figures_audit.py`; `python code/assemble.py`; `python code/build_docx.py`; `python code/verify_paper.py`; `python code/make_dmkd.py`

Bootstrap imputation is called BI in the paper and `MI` in the code and result files.

## Use of AI
A large language model (Claude, Anthropic) wrote the code and ran the analyses under the direction of the author, as described in Section 4.6 of the paper.

## License
MIT, see `LICENSE`. The license covers this repository only; the two datasets keep the terms of their sources.
