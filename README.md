# RecallRadar

**Early-warning system for emerging vehicle defects.** RecallRadar groups public NHTSA
complaints that describe the same failure, watches how fast each group grows, raises a ranked
warning with evidence, and measures how many weeks before the real recall it would have warned.

> Educational portfolio project. Alerts are statistical signals from public complaints. They are
> not safety findings or legal advice, and the project does not judge or rank car manufacturers.

**Status:** in development. Phase 1 (setup) is done.

## Set up (Windows)
```powershell
cd RecallRadar
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e .
pytest -q
```

Data sources, columns and why each is kept: [docs/data_dictionary.md](docs/data_dictionary.md).
