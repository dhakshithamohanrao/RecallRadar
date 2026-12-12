# RecallRadar

**Early-warning system for emerging vehicle defects.** RecallRadar groups public NHTSA
complaints that describe the same failure, watches how fast each group grows, raises a ranked
warning with evidence, and measures how many weeks before the real recall it would have warned.

> Educational portfolio project. Alerts are statistical signals from public complaints. They are
> not safety findings or legal advice, and the project does not judge or rank car manufacturers.

**Status:** in development. Phases 1 (setup) and 2 (data exploration, scope) are done: see
[notebooks/01_eda.ipynb](notebooks/01_eda.ipynb).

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

Data sources, columns and why each is kept: [docs/data_dictionary.md](docs/data_dictionary.md).
