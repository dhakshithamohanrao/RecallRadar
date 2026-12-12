# RecallRadar

[![CI](https://github.com/dhakshithamohanrao/RecallRadar/actions/workflows/ci.yml/badge.svg)](https://github.com/dhakshithamohanrao/RecallRadar/actions/workflows/ci.yml)

**[Open the live dashboard: recallradar.streamlit.app](https://recallradar.streamlit.app)** (free hosting: if it sleeps, wake it up with the button and wait a moment)

**Early-warning system for emerging vehicle defects.** RecallRadar groups public NHTSA
complaints that describe the same failure, watches how fast each group grows, raises a ranked
warning with evidence, and measures how many weeks before the real recall it would have warned.

> Educational portfolio project. Alerts are statistical signals from public complaints. They are
> not safety findings or legal advice, and the project does not judge or rank car manufacturers.

**Status:** version 1.1: all core phases and the first upgrade (trust checks) are done. One-page summary: [docs/write_up.md](docs/write_up.md).
What happened in each phase: [docs/progress_log.md](docs/progress_log.md).

| Home | One warning with its evidence |
|---|---|
| ![Home page with the main results](docs/screenshots/home.jpg) | ![Trend chart and complaints behind one warning](docs/screenshots/issue.jpg) |

## Run the dashboard (about 3 minutes)
All files the dashboard needs are in this repository: no data download, no API key, no graphics card.
You need [Python 3.12](https://www.python.org/downloads/) and [Git](https://git-scm.com/downloads).

**Windows (PowerShell)**
```powershell
git clone https://github.com/dhakshithamohanrao/RecallRadar.git
cd RecallRadar
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app/Home.py
```

**macOS or Linux**
```bash
git clone https://github.com/dhakshithamohanrao/RecallRadar.git
cd RecallRadar
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app/Home.py
```

The browser opens at <http://localhost:8501>. If it does not, open that address yourself.
Stop the dashboard with `Ctrl+C` in the terminal. Next time, only the last command is needed.

| Problem | Solution |
|---|---|
| Streamlit asks for an email | Press Enter to skip it |
| `Port 8501 is already in use` | Add `--server.port 8502` to the last command |
| `py` is not recognised, or 3.12 is not found | Install Python 3.12 from python.org, then open a new terminal |
| `No module named streamlit` | Run the `pip install` line again, inside the `RecallRadar` folder |

### With Docker instead
```bash
docker build -t recallradar .
docker run --rm -p 8501:8501 recallradar
```

### Optional API
```powershell
.venv\Scripts\python -m pip install -r requirements-api.txt
.venv\Scripts\python -m uvicorn api.main:app --port 8000
```
Open <http://localhost:8000/docs> to try it. Example: `http://localhost:8000/alerts?make=ford&status=open&only_new=true`

| Address | Returns |
|---|---|
| `/health` | Whether the service runs, and how old the data is |
| `/alerts` | Alerts, with filters for status, make, model and component |
| `/alerts/{alert_id}` | One alert with extracts of the complaints behind it |
| `/issues/{issue_id}` | One group of similar complaints and its alerts |

## How it works
```mermaid
flowchart LR
    A[NHTSA files<br/>complaints, recalls,<br/>investigations] --> B[Clean tables]
    B --> C[Text embeddings]
    C --> D[Issues: complaints<br/>about the same failure]
    D --> E[Monthly counts<br/>per vehicle]
    E --> F[Learned ranking<br/>20 warnings a month]
    F --> G[Backtest against<br/>real recalls]
    F --> H[data/artifacts]
    G --> H
    H --> I[Dashboard]
    H --> J[API]
```

## Results
Test period: 1,420 recalls dated 2022-2025. Every method raises the same 20 warnings a month; all
settings were fixed on 2017-2021 before the test period was scored.

| Method | Warnings that proved right | Recalls caught | New warnings only: right | New warnings only: caught |
|---|---|---|---|---|
| Random warnings on issues | 19.6% | 8.7% | 11.1% | 4.0% |
| Best simple baseline (Poisson test on the official component) | 23.0% | 11.4% | 13.5% | 5.8% |
| **Main method: issues + learned ranking** | **28.2%** (25.3-31.1) | **14.5%** (12.6-16.2) | **17.6%** (14.8-20.5) | **7.3%** (5.9-8.6) |
| Official component + learned ranking | 29.0% | 15.4% | 20.6% | 8.2% |

![Results of all methods with 95% ranges](docs/screenshots/results.png)

**What this means, including what did not work**
- **A third of the warnings repeat known problems:** a recall or investigation on the same vehicle and component
  already existed in the year before. "New warnings only" leaves them out. This view was added after the test
  period had been scored; no method was changed.
- **On new warnings the lead over simple methods may be chance:** +1.5 points over the Poisson test and +1.3 over the
  count rule, p = 0.20 and 0.31 after correcting for several comparisons. The lead over random warnings is real.
- On all warnings the main method beats every simple baseline (paired 95% range against the best: +1.3 to +4.8 points).
- **The learned ranking helps, the grouping by meaning does not** catch more recalls: official labels
  with the same ranking do as well.
- **"Caught" means same vehicle and component, not the same failure.** Of 50 early warnings read one by
  one, 38% were about the failure of the recall, 14% were related and 48% were not. For the same
  failure, the share of recalls caught is therefore nearer 5 to 8%.
- It works better for recalls influenced by the safety regulator (42% caught) than by manufacturers (11%),
  which mostly start from warranty data that no complaint shows.
- Details, charts and error analysis: [notebooks/05_error_analysis.ipynb](notebooks/05_error_analysis.ipynb).

### Is it luck? The trust checks
The method was not changed for these tests.

| Question | Answer |
|---|---|
| Other settings? | Ahead of the best simple method in 14 of 16 variants, clearly in 11. Not with 50 warnings a month, or when 5 complaints are required. |
| Other years? | Ahead of random in every year from 2018 to 2026. Behind the Poisson test in 2021 and 2024. |
| Investigations instead of recalls? | 44% of 124 caught, but random warnings on the same issues catch 37%: no clear difference. |
| Does it find a planted defect? | **Only 26%** of artificial defects with 5 extra complaints a month. A plain growth test finds 96%. |
| Where is it blind? | None of the 676 recalls with fewer than 3 complaints in the year before was caught; 65% with 30 or more. |

**In one line:** the result is better than luck and fairly stable, but the ranking has learned *which cars and parts usually get
recalled* and overlooks clear new problems. Combining it with the growth test is the obvious next step.

Limits and what it must not be used for: [model card](docs/model_card.md) and [data sheet](docs/data_sheet.md).
All checks with numbers: [notebooks/06_trust_checks.ipynb](notebooks/06_trust_checks.ipynb).

## Set up for development (Windows)
Only needed to rebuild the data and the models or to run the tests.
```powershell
cd RecallRadar
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt -c requirements-lock.txt
pip install -e .
# optional, much faster text embedding on an NVIDIA GPU:
# pip install --force-reinstall --no-deps "torch==2.15.0+cu132" --index-url https://download.pytorch.org/whl/cu132
pytest -q
ruff check .
```
To run only the tests, the much smaller `requirements-test.txt` is enough. GitHub runs them on every push.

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
| 6 Trust checks | `python pipelines/run_trust.py`, `python pipelines/run_label_check.py` | `data/processed/trust/` |
| 7 Dashboard files | `python pipelines/run_export.py` | `data/artifacts/` |

Data sources, columns and why each is kept: [docs/data_dictionary.md](docs/data_dictionary.md).

## Label complaints yourself
All hand labels so far were made by an AI assistant. To check them, two people can label the same complaints without seeing
each other's answers (the first 50 take about 20 minutes):
```powershell
.venv\Scripts\python -m streamlit run tools/label_complaints.py
.venv\Scripts\python pipelines/run_label_check.py
```
The second command needs the development setup. It reports how well the readers agree.

## Data and privacy
Complaints, recalls and investigations are public data of the US National Highway Traffic Safety
Administration (NHTSA). Complaints are unverified statements by the public. The columns with
vehicle identification numbers, names, towns and dealers are never loaded. Phone numbers, email addresses and street addresses
that are recognised inside the texts are masked, and only short extracts are published here.
NHTSA has no part in this project and does not endorse it.
