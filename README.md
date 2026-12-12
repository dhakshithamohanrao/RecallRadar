# RecallRadar

**Early-warning system for emerging vehicle defects.** RecallRadar groups public NHTSA
complaints that describe the same failure, watches how fast each group grows, raises a ranked
warning with evidence, and measures how many weeks before the real recall it would have warned.

> Educational portfolio project. Alerts are statistical signals from public complaints. They are
> not safety findings or legal advice, and the project does not judge or rank car manufacturers.

**Status:** phases 1 to 8 of 12 are done (data, text models, issues, alerts, backtest). Next: the
dashboard. What happened in each phase: [docs/progress_log.md](docs/progress_log.md).

## Results
Test period: 1,420 recalls dated 2022-2025. Every method raises the same 20 warnings a month; all
settings were fixed on 2017-2021 before the test period was scored.

| Method | Warnings that proved right | Recalls caught | Detectable recalls caught |
|---|---|---|---|
| Random warnings on issues | 19.6% | 8.7% | 20.3% |
| Best simple baseline (Poisson test on the official component) | 23.0% | 11.4% | 26.6% |
| **Main method: issues + learned ranking** | **28.2%** (25.3-31.1) | **14.5%** (12.6-16.2) | **33.7%** |
| Official component + learned ranking | 29.0% | 15.4% | 35.1% |

![Results of all methods with 95% ranges](docs/screenshots/results.png)

**What this means, including what did not work**
- The main method beats every simple baseline (paired 95% range against the best: +1.3 to +4.8 points).
- **The learned ranking helps, the grouping by meaning does not** catch more recalls: official labels
  with the same ranking do as well.
- **"Caught" means same vehicle and component, not the same failure.** Of 50 early warnings read one by
  one, 38% were about the failure of the recall, 14% were related and 48% were not. For the same
  failure, the share of recalls caught is therefore nearer 5 to 8%.
- It works better for recalls influenced by the safety regulator (42% caught) than by manufacturers (11%),
  which mostly start from warranty data that no complaint shows.
- Details, charts and error analysis: [notebooks/05_error_analysis.ipynb](notebooks/05_error_analysis.ipynb).

## Set up (Windows)
```powershell
cd RecallRadar
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e .
# optional, much faster text embedding on an NVIDIA GPU:
# pip install --force-reinstall --no-deps "torch==2.15.0+cu132" --index-url https://download.pytorch.org/whl/cu132
pytest -q
```

## Get the data and build the tables
1. Download from `https://static.nhtsa.gov/odi/ffdd/` into `data/raw/` and unzip:
   `cmpl/FLAT_CMPL.zip`, `rcl/FLAT_RCL_PRE_2010.zip`, `rcl/FLAT_RCL_POST_2010.zip`, `inv/FLAT_INV.zip`
   (406 MB zipped, 2.4 GB unzipped; this project used the files of 2026-12-12).
2. `python pipelines/run_all.py` rebuilds everything (about 40 minutes with an NVIDIA GPU), or run the stages
   one by one:

| Stage | Command | Writes |
|---|---|---|
| 1 Clean tables | `python pipelines/run_ingestion.py` | `data/interim/` |
| 2 Embeddings, classifier | `python pipelines/run_text.py` | `data/processed/`, `models/` |
| 3 Issues | `python pipelines/run_clustering.py` (and `--tfidf`) | `data/processed/` |
| 4 Alerts | `python pipelines/run_detection.py` | `data/processed/` |
| 5 Evaluation | `python pipelines/run_evaluation.py` | `data/processed/`, MLflow |
| 6 Dashboard files | `python pipelines/run_export.py` | `data/artifacts/` |

Data sources, columns and why each is kept: [docs/data_dictionary.md](docs/data_dictionary.md).
