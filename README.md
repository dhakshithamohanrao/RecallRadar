# RecallRadar

**Early-warning system for emerging vehicle defects.** RecallRadar groups public NHTSA
complaints that describe the same failure, watches how fast each group grows, raises a ranked
warning with evidence, and measures how many weeks before the real recall it would have warned.

> Educational portfolio project. Alerts are statistical signals from public complaints. They are
> not safety findings or legal advice, and the project does not judge or rank car manufacturers.

**Status:** in development. Phases 1 to 6 are done: setup, [data exploration](notebooks/01_eda.ipynb),
clean master tables, the [baselines](notebooks/04_detection.ipynb) that the main method must beat, a
[comparison of text models](notebooks/02_text.ipynb) and the [grouping into issues](notebooks/03_clustering.ipynb). What happened in each phase: [docs/progress_log.md](docs/progress_log.md).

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
2. `python pipelines/run_ingestion.py` (about 3 minutes) writes the clean tables to `data/interim/`.

Data sources, columns and why each is kept: [docs/data_dictionary.md](docs/data_dictionary.md).
