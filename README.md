# RecallRadar

[![CI](https://github.com/dhakshithamohanrao/RecallRadar/actions/workflows/ci.yml/badge.svg)](https://github.com/dhakshithamohanrao/RecallRadar/actions/workflows/ci.yml)

**[Open the live dashboard: recallradar.streamlit.app](https://recallradar.streamlit.app)** (free hosting: if it sleeps, wake it up with the button and wait a moment)

**Early-warning system for emerging vehicle defects.** RecallRadar groups public NHTSA
complaints that describe the same failure, watches how fast each group grows, raises a ranked
warning with evidence, and measures how many weeks before the real recall it would have warned.

> Educational portfolio project. Alerts are statistical signals from public complaints. They are
> not safety findings or legal advice, and the project does not judge or rank car manufacturers.

**Status:** version 1.6: all core phases and six upgrades (trust checks, smarter detection, language tools, chance per warning, monthly self-update, product polish) are done. One-page summary: [docs/write_up.md](docs/write_up.md).
What happened in each phase: [docs/progress_log.md](docs/progress_log.md).

| Home | One warning with its evidence |
|---|---|
| ![Home page with the main results](docs/screenshots/home.jpg) | ![Trend chart and complaints behind one warning](docs/screenshots/issue.jpg) |

| Describe a problem in your own words | Every warning in short, with quotes |
|---|---|
| ![Search by meaning](docs/screenshots/search.jpg) | ![Counted facts and quotes of one warning](docs/screenshots/brief.jpg) |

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

Without settings the API is open, which is meant only for your own computer. To ask for keys, make one with
`python tools/make_api_key.py` and put its hash (never the key) into the environment variable `RECALLRADAR_API_KEYS`; callers then send the key in
the `X-API-Key` header. Each key may make 60 requests a minute (`RECALLRADAR_RATE_LIMIT`). Speed test: `python tools/load_test.py`.

## How it works
```mermaid
flowchart LR
    A[NHTSA files<br/>complaints, recalls,<br/>investigations] --> B[Clean tables]
    B --> C[Text embeddings]
    C --> D[Issues: complaints<br/>about the same failure]
    D --> E[Monthly counts<br/>per vehicle]
    E --> F[20 warnings a month:<br/>15 learned ranking, 5 fast growth,<br/>none on known problems]
    F --> G[Backtest against<br/>real recalls]
    F --> H[data/artifacts]
    G --> H
    H --> I[Dashboard]
    H --> J[API]
```

## Results
Test: 1,420 recalls dated 2022-2025, replayed month by month. Every method raises 20 warnings a month. **Only warnings about
problems that were not yet officially known count.**

| Method | Warnings that proved right | Recalls caught |
|---|---|---|
| Random warnings | 11.8% | 5.4% |
| Simple method (Poisson test) | 12.5% | 7.7% |
| Version 1: learned ranking only | 17.6% | 7.3% |
| **Version 2 (current): skips known problems, 5 places for fast growth** | **16.6%** (14.3-19.0) | **8.9%** (7.5-10.4) |
| Official component labels, same ranking | 21.5% | 11.0% |

![Results of all methods with 95% ranges](docs/screenshots/results.png)

**What version 2 improved**

| | Version 1 | Version 2 |
|---|---|---|
| Recalls caught by new warnings | 7.3% | 8.9% |
| Artificial new defects found | 31% | 92% |
| Warnings a month needed to catch the same 7.3% of recalls | 20 | 14 |
| False alarms a month at that level | 14 | 11 |

**What this means, including what did not work**
- **It is modest.** Five in six warnings are false alarms. Most recalls start from data that only manufacturers have.
- **The lead over random warnings is real; the lead over the simple method may be chance** (+1.2 points, p = 0.27 after correction).
- **Grouping complaints by meaning does not catch more recalls.** The official component labels with the same ranking do better
  (+2.0 points). The groups are kept because they say *what* is wrong, not only which part.
- **The gain in recalls comes from skipping known problems.** The 5 places for fast growth find artificial defects, but with real recalls they
  prove right no more often than random warnings (12%). They are an insurance against new problems, not a better score.
- **More complex detectors did not help:** corrections for cars on the road and for seasons, negative binomial, pooling and change points
  were no better than the simple growth test on 2017-2021.
- **Grouping again every quarter** found 234 new kinds of failures (for example sudden braking without reason, 2022), but not more recalls (8.7%).
- **"Caught" means same vehicle and component, not the same failure.** Of 50 early warnings of version 1 read one by
  one, 38% were about the failure of the recall, 14% were related and 48% were not.
- **The test is not fully blind any more:** the settings were chosen on 2017-2021, but the ideas for version 2 came from looking at later years.

All numbers: [notebooks/07_smarter_detection.ipynb](notebooks/07_smarter_detection.ipynb). Version 1 with known problems included (28% right,
14.5% caught): [notebooks/05_error_analysis.ipynb](notebooks/05_error_analysis.ipynb).

### Do the language tools help?
Every tool was compared with a simple method on cases it had not seen. Two small models (22 and 88 MB) run on one computer;
no large language model and no paid service is used.

| Task | Simple method | Language tool | Used? |
|---|---|---|---|
| Find the right issue for a recall text (first 10 of 595) | 47% with plain words | **62%** with the small search of the dashboard | Yes |
| Find complaints about a recall (first 10 of 231,000) | 44% with plain words | **50%** with words, meaning and a small reader model | Offline |
| Name the component (macro F1) | 0.68 with word counts | **0.70** with a fine-tuned small model | Compared only |
| The same with 16 examples per component | 0.37 | **0.56** | Compared only |
| Find copies with small changes | 12% with equal text | **84%** with meaning and letters | Compared only |
| Match a recall to an issue (AUC, 0.5 is guessing) | **0.87** with similar meaning | 0.79 with the reader model | **No, not better** |

- **Plain rules beat meaning for facts:** word rules name the right part in 85% and the right symptom in 74% of 100 fresh complaints; the closest description by meaning
  reaches 59% and 49%. An AI assistant made these labels.
- **The summaries cannot invent anything:** they hold only counts and quotes. An automatic check of all 2,380 found no wrong one, and in 50 quotes read one by one 46 said what went wrong.
- **Search by meaning alone was worse than plain words** for finding single complaints (26% against 44%).
- **Left out on purpose:** text written by a large language model, a chat and an AI judge based on such a model.

All numbers: [notebooks/08_language_tools.ipynb](notebooks/08_language_tools.ipynb).

### How sure is a warning?
Every warning now shows its chance that a recall or investigation follows within 12 months, a range, and the three facts that move it most.

- **A stated chance can be trusted:** after a step-wise correction learned on earlier years, it is off by 1.4 points on average in 2022-2025 (before: 3.8).
- **But warnings hardly differ:** almost all lie between 10% and 20%, and the range is about ±7 points. In 2022-2025 the truth was inside it in 19 of 20 groups.
- **Does the learned ranking beat the simple 0-100 score? Not reliably.** Among the top 20 of each month it was right 28% of the time in 2022-2025 against 13%,
  but in 2017-2020 the simple score was better (20% against 15%). The model leans on the component and the age of the car, and the parts that get recalled change.
- **Tried and not used:** thresholds from the cost of a miss (no better than 20 warnings a month), extra weight on rare outcomes, blends of both scores.
  Warnings on sister models (models named together in earlier recalls) are shown as context: they do not make a warning more likely to be right.

All numbers: [notebooks/09_alert_ranking.ipynb](notebooks/09_alert_ranking.ipynb).

### Is it luck? The trust checks of version 1
| Question | Answer |
|---|---|
| Other settings? | Ahead of the best simple method in 14 of 16 variants, clearly in 11. Not with 50 warnings a month, or when 5 complaints are required. |
| Other years? | Ahead of random in every year from 2018 to 2026. Behind the Poisson test in 2021 and 2024. |
| Investigations instead of recalls? | 44% of 124 caught, but random warnings on the same issues catch 37%: no clear difference. |
| Does it find a planted defect? | Only 26% of artificial defects with 5 extra complaints a month. This led to version 2. |
| Where is it blind? | None of the 676 recalls with fewer than 3 complaints in the year before was caught; 65% with 30 or more. |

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
2. For the language tools, put the model [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) (88 MB) into the folder named in `config/config.yaml` (`ai.reader_model`).
3. `python pipelines/run_all.py` rebuilds everything as one Prefect flow (about an hour with an NVIDIA GPU), or run the stages
   one by one:

| Stage | Command | Writes |
|---|---|---|
| 1 Clean tables | `python pipelines/run_ingestion.py` | `data/interim/` |
| 2 Embeddings, classifier | `python pipelines/run_text.py` | `data/processed/`, `models/` |
| 3 Issues | `python pipelines/run_clustering.py` (and `--tfidf`) | `data/processed/` |
| 4 Alerts | `python pipelines/run_detection.py` | `data/processed/` |
| 5 Evaluation | `python pipelines/run_evaluation.py` | `data/processed/`, MLflow |
| 6 Trust checks | `python pipelines/run_trust.py`, `python pipelines/run_label_check.py` | `data/processed/trust/` |
| 7 Smarter detection | `python pipelines/run_smarter.py`, `python pipelines/run_refit.py` | `data/processed/smarter/` |
| 8 Language tools | `python pipelines/run_ai.py` (about 20 minutes) | `data/processed/ai/` |
| 9 Chance per warning | `python pipelines/run_ranking.py` (about 1 minute) | `data/processed/ranking/` |
| 10 Dashboard files | `python pipelines/run_export.py` | `data/artifacts/` |
| 11 Start of monthly updates | `python pipelines/run_refresh.py --make-state` | `data/state/` |

Data sources, columns and why each is kept: [docs/data_dictionary.md](docs/data_dictionary.md).

## Monthly update
GitHub updates the data by itself on the 15th of every month ([refresh.yml](.github/workflows/refresh.yml)), in about 10 minutes:
1. Download the newest NHTSA files and check every table against 46 rules.
2. **Drift checks:** same columns as last time, older complaints still there, a normal number of complaints, normal text lengths and a
   normal mix of car parts. If a check fails, the update stops and the dashboard keeps the last good data.
3. Only the new complaints are read by the sentence model and joined to the existing issues (no graphics card needed).
4. New warnings for the new month, chances, briefs and dashboard files; warnings that were already published never change.
5. The new files are committed, and the live dashboard picks them up.

The same on your computer, with the files already in `data/raw/`:
```powershell
.venv\Scripts\python pipelines/run_refresh.py
```
It starts from `data/state/` (the issues and the issue of every earlier complaint, 4 MB). After a full rebuild, `run_all.py` writes that folder again.
The About page shows when the last update ran and what each check found. Every run also writes one JSON line per log message to `logs/recallradar.jsonl`.

## Label complaints yourself
All hand labels so far were made by an AI assistant. To check them, two people can label the same complaints without seeing
each other's answers (the first 50 take about 20 minutes):
```powershell
.venv\Scripts\python -m streamlit run tools/label_complaints.py
.venv\Scripts\python pipelines/run_label_check.py
```
The second command needs the development setup. It reports how well the readers agree.

## Your notes in the dashboard
On a warning's page you can vote (useful or false alarm), mark it reviewed or dismissed, watch the car and download a one-page PDF.
The Warnings page then shows where each warning stands now (New, Rising, Steady, Calmer, Reviewed, Dismissed, Closed), the
Digest page sums up the month, and the Monitoring page shows the data's age, the checks and your votes.

Your clicks are kept in `data/feedback/feedback.db` on your own computer. This file is **not** sent to GitHub. To take your
notes to another computer, use *Download my feedback* on the Monitoring page there and *Upload* on the other one. On the free
online app the notes are lost whenever the host restarts the app. No e-mails are sent: that would need a mail account.

## Data and privacy
Complaints, recalls and investigations are public data of the US National Highway Traffic Safety
Administration (NHTSA). Complaints are unverified statements by the public. The columns with
vehicle identification numbers, names, towns, owners' states and dealers are never loaded. The state of the incident is
only counted per state (groups under 10 left out) for the state map. Phone numbers, email addresses, street addresses, web addresses and names of people
that are recognised inside the texts are masked, and only short extracts are published here.
NHTSA has no part in this project and does not endorse it.
