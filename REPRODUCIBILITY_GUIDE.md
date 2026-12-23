# Reproducibility guide

## Environment
Windows 11, Python 3.12, 16 threads. Main packages: lingam 1.13.0, scikit-learn 1.10.0, numpy 2.2.6, pandas 3.1.2, scipy 1.13.1, statsmodels 0.15.0, matplotlib 3.11.2, joblib 1.6.0, python-docx 1.2.0. The full list is in `requirements.txt`.

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

Run everything from the project folder. `lingam` 1.13.0 needs a small patch for scikit-learn 1.10, which `code/official.py` applies on import.

## Data
- Bangladesh 2025: supplement S1 of 10.1371/journal.pntd.0014661, saved as `data/candidates/bd2025/journal.pntd.0014661.s001.xlsx`.
- Jamalpur (data audit only): 10.17632/6fsrsk3mb8.2.

The data are not redistributed here.

## Steps
| Step | Command | Output | Time on 14 processes |
|---|---|---|---|
| 1 Tests | `python code/test_core.py`, `test_official.py`, `test_audit.py` | console | minutes |
| 2 Main study and first extension | `python code/official.py sim` | `results/official/parts/` | about 11 h |
| 3 Analysis of step 2 | commands in `README.md`, step 6 | `results/official/*.csv` | minutes |
| 4 Second extension | `python code/audit_sim.py run` | `results/audit/parts/` | 8.1 h |
| 5 Tests and effect sizes | `python code/audit_analyze.py` | `results/audit/*.csv` | 2 min |
| 6 Calibration | `python code/audit_cal.py`, then `python code/audit_cal_summary.py` | `results/audit/cal_*.csv`, `main_metrics.csv` | 1 to 2 min |
| 7 Dengue | `python code/official_app.py match 400`, then `real`; `python code/audit_dengue.py` | `results/official/bd_*`, `results/audit/dengue_sensitivity.csv` | about 1 h for the dengue stage of step 3 and 15 min for the sensitivity runs |
| 8 Our own implementation (secondary) | `README.md`, steps 2 to 5 | `results/` | several hours |
| 9 Third extension | `python code/audit2_sim.py run`; `audit2_pkgmi.py run`; `audit2_dengue.py`; `audit2_analyze.py A`, then `B` | `results/audit2/` | 172 min; 18 min; 2 min; 2 min |
| 10 Fourth extension | `python code/audit3_sim.py run`; `audit3_analyze.py`; `audit3_dengue.py`; `audit3_verify.py stats`, `steps`, `bias` | `results/audit3/` | 227 min; minutes |
| 11 Figures and paper | `python code/figures_audit.py`, `assemble.py`, `build_docx.py`, `verify_paper.py`, `make_dmkd.py` | `figures/`, `report/` | 1 min |

Simulations save one file per cell and continue where they stopped. `figures_audit.py` also redraws the figures of `figures.py`.

## Checks made
- Three datasets of the second extension were generated again in a new process. Every confidence value was identical (largest difference 0).
- The ten tests of the second extension were recomputed from the raw files with separate code. Means and p-values agreed.
- `P.P` in the component study equals the package m-LiNGAM of the structure study to four decimals in all nine metrics shown, except one value of the calibration intercept (-1.3421 and -1.3422) and one of ECE (0.0267 and 0.0266).
- `code/verify_paper.py` compares all Word tables with `paper.md` and checks 160 numbers in the text against the result files.

## Known limits
- Results were checked on one computer. Other versions of the linear algebra libraries may change last digits, and a bootstrap edge at the edge of selection may then flip.
- Steps 2, 4, 8, 9 and 10 were not rerun in full after they finished. The main findings were repeated on new graphs in step 9, and three of its datasets were regenerated exactly (`code/audit2_check.py`).
