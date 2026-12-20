# LiNGAM edge-confidence calibration study

Code and result tables for "Calibrating Edge Selection Confidence in Missingness-Aware LiNGAM: A Simulation Benchmark Under MNAR and Finite Samples, with a Bangladesh Dengue Application".

- `code/`: all scripts. `results/official/`: primary result tables. `results/*.csv`: secondary variant and data audit. `figures/`: figures of the paper.
- `report/00_protocol.md`: hypotheses and design, with Amendments 1 (dataset change), 2 (robustness extension) and 3 (official implementation).

## Setup
Python 3.12. Create a virtual environment and run `pip install -r requirements.txt`.

## Data (not included)
Download the files from their sources and place them here:
- Bangladesh 2025 dengue data: supplement S1 of doi:10.1371/journal.pntd.0014661, saved as `data/candidates/bd2025/journal.pntd.0014661.s001.xlsx`
- Jamalpur file (data audit only): doi:10.17632/6fsrsk3mb8.2, the CSV saved in `data/raw/`

The simulations need no external data. Their raw output (`.pkl`, about 150 MB) is not included; the scripts regenerate it from fixed seeds. The manuscript text is not included, so `code/assemble.py` and `code/build_docx.py` are here for reference only.

## Reproduce
The primary results use `mLiNGAM` from `lingam` 1.13.0 (step 6). Steps 2 to 5 produce the secondary variant, our own implementation, reported in Section 6.8.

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
7. `python code/data_quality.py`; `python code/figures.py`; `python code/assemble.py`; `python code/build_docx.py`

## License
MIT, see `LICENSE`. The license covers this repository only; the two datasets keep the terms of their sources.
