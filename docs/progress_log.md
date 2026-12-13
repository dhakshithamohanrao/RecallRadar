# Progress log
What was done in each phase, what went wrong and what was decided.

## Phase 1 - Setup (2026-12-12)
- Python 3.12 venv, installable package `recallradar`, one config file, logger, 3 tests.
- Exact versions in `requirements-lock.txt` (CPU torch; see README for the GPU build).

## Phase 2 - Data and scope (2026-12-12)
- Files: 2,277,123 complaint rows, 331,039 recall rows, 154,518 investigation rows.
- `FLAT_RCL.zip` from the blueprint is gone: recalls are now a pre-2010 and a post-2010 file.
- Encoding is UTF-8 (the blueprint's example says latin-1). 5 broken recall rows before 2010.
- One complaint is repeated per component: 2.20 million vehicle rows = 1.62 million complaints.
  Everything downstream counts ODI numbers, not rows.
- About 30% of complaints since 2013 mention a recall and about 12% are recall notices or
  missing repair parts. They follow a recall, so they are flagged and kept out of alerts.
- Ceiling: in the test period 1,420 recalls, 475 (33%) have 5+ earlier complaints on the same
  component label. NHTSA-initiated recalls 84%, manufacturer-initiated 28%.
- Scope: top 25 makes, received 2013-2026, dev 2014-2021, test recalls 2022-2025.

## Phase 3 - Clean master tables (2026-12-12)
- `python pipelines/run_ingestion.py` (194 s): 866,033 complaints, 4,337 recall campaigns
  (9,848 campaign-model rows), 373 investigations. 9 table checks and 45 tests pass.

| Complaint rows | Count |
|---|---|
| Loaded | 2,277,123 |
| Dropped: not a vehicle | 72,748 |
| Dropped: received before 2013 | 899,667 |
| Dropped: make not in the top 25 | 85,329 |
| Merged: repeated component rows | 353,346 |
| **Unique complaints kept** | **866,033** |

- Model names: 1,982 spellings became 1,313 families (C300 and C 300, F-250 and F-250 SD, X5 and
  X5 SAV). 98% of recall rows now name a model that also appears in the complaints.
- Components: grouped by the top-level label into 19 groups plus Other (6.4% of complaints). The
  blueprint's finer example (battery apart from electrical) was dropped: recalls use detailed
  labels, but 95% of electrical complaints only say ELECTRICAL SYSTEM, so they could never match.
- Flags, not deletions: 69,937 recall notices, 105,755 that name an existing campaign, 2,390
  copies, 4,004 very short, 434 not English.
- Mistake found by reading samples: the first notice rule also caught genuine failures where the
  operator wrote "the VIN was not included in NHTSA campaign number ...". It was narrowed, which
  kept about 47,000 complaints in play.
- Personal data: VIN, dealer, city and operator fields are never loaded; phone numbers (22,595
  texts), e-mails and VINs inside the text are masked. A dealer name can still appear in a text.

## Phase 4 - Baselines and the evaluation harness (2026-12-12)
Built the measuring stick first: monthly series, detectors, alert rules, recall matching, lead
time, coverage, false alarms, bootstrap ranges, MLflow logging. 68 tests pass, including the
leakage test (shuffling or deleting future months never changes a past alert).

Test period (1,420 recalls dated 2022-2025, 519 detectable), same budget of 50 alerts a month:

| Method | Coverage | Detectable recalls | Median lead | False alarms |
|---|---|---|---|---|
| Chance: random busy series (20 runs) | 14.0% | 38.0% | 28 weeks | 84.1% |
| A: count vs 12-month average | 16.1% | 43.9% | 25 weeks | 81.9% |
| A2: Poisson test | 15.0% | 41.0% | 28 weeks | 82.7% |
| B: keywords in the text + Poisson | 12.3% | 33.5% | 25 weeks | 85.0% |

- **Simple detectors are hardly better than chance.** Popular cars have many complaints and many
  recalls, so even random alerts on busy series "warn" early. Without the chance row, 16% coverage
  with 25 weeks of lead would have looked like a result.
- Additions to the blueprint: a chance baseline, an equal alert budget for every method, coverage
  of detectable recalls, and alerts dated on the first day after the month.
- **Decision changed after a first look at test numbers:** the warning window went from 24 to 12
  months. With 24 months the same alert could count as an early warning and as a false alarm.
  The change lowers every method's coverage (baseline A: 28.8% at 100 alerts a month and 24
  months, 16.1% now). Thresholds are still tuned on dev only.
- Bugs found by tests: a crash when no recall has an early alert; "steering wheel" counted as
  Wheels and tires in the keyword rules.

## Phase 5 - Text models and the component classifier (2026-12-12)
All 866,033 complaints were embedded in about 2 minutes on an RTX 4080 SUPER (6,900 per second).
Trained on 200,000 complaints from 2014-2021, tested on 100,000 from 2022-2025, 18 components:

| Model | Macro F1 | Accuracy | Guess is on the owner's list |
|---|---|---|---|
| Keyword rules | 0.546 | 60.3% | 68.2% |
| **TF-IDF + logistic regression** | **0.676** | **72.9%** | **81.2%** |
| Embeddings + logistic regression | 0.636 | 68.2% | 76.7% |

- **TF-IDF beats embeddings on this task.** Component names have their own vocabulary.
- **Embeddings win on new technology.** Driver-assistance complaints grew from 0% (2014) to 4.7%
  (2025) of all complaints. TF-IDF finds 41% of them, embeddings 73% (F1 0.50 against 0.56).
- 30 wrong predictions read by hand: 12 several plausible components, 8 new technology, 4 guess was
  on the owner's list, 3 misfiled official label, 3 too little information.
- Stability and traction control has only 54 test complaints (the label is hardly used as first
  component any more), which lowers every model's macro F1.
- The exported model (23 MB) is not in Git; `python pipelines/run_text.py` rebuilds it. Its scores
  are in `models/model_meta.json`.

## Phase 6 - Grouping complaints into issues (2026-12-12)
- Fitted on complaints received 2014-2021 (up to 20,000 per component): embeddings, UMAP to 8
  dimensions, HDBSCAN. 1,146 issues in 18 components; 36-61% of the fitted complaints are noise.
- Every usable complaint then joins the nearest issue of a component it names, if the similarity is
  at least 0.60: 699,378 assigned, 12% unassigned.
- First trial grouped complaints by the hotline template. Removing template sentences and the
  vehicle's name before embedding fixed most of it.
- **77 of 100 random issues are coherent** (5 random complaints read per issue). Weak ones: 10
  mixtures, 7 report style ("owns, repaired, diagnosed"), 4 recall talk without a failure, 2 other.
  Read by the AI assistant, not yet checked by a person: `data/labelled/cluster_validation.csv`.
- Known weaknesses: the largest issues are vague catch-alls, and one failure can be split over
  several issues (dim headlights in three). To be handled in Phase 7.
- The share of complaints that fit no known issue grows from 11% (2022) to 17% (2026): new kinds of
  problems appear after the fit.
- TF-IDF ablation at the same threshold: 1,187 issues but 57% unassigned. The two similarity scales
  are not directly comparable; Phase 8 decides which gives earlier warnings.

## Phase 7 - Series, detectors and alerts (2026-12-12)
All choices below were made on dev alerts (2017-2021) only.
- **Growth detectors alone do not work.** Poisson, EWMA and CUSUM on issue series were no better than
  the plain rule "3 complaints in a month". As a predictor of a recall, growth has an AUC of 0.515.
- **The alert budget of Phase 4 was too generous.** With 50 alerts a month and a 12-month cooldown,
  about every series that qualifies (60 a month) is alerted once, so the ranking never matters. Now:
  the 20 strongest new warnings per month for every method. The Phase 4 table is not comparable.
- **Learned ranking:** LightGBM on 13 facts known at the alert date (volume, share, growth, severity,
  vehicle age, spread over vehicles, component). Walk-forward: the model for year Y learns only from
  months whose outcome was known before Y. Tests prove that later complaints and recalls change nothing.
- Known investigations improve the ranking but are not used in the main method: a warning after the
  regulator opened a case is not early.
- 144 issues that are mostly recall talk are not monitored; near-duplicates are joined (595 issues).
- Complaints that fit no issue are watched per make and component (223 coarse alerts).
- `severity_score` (0-100): 40% share with crash, fire or injury, 30% volume, 30% growth, fixed scales.

## Phase 8 - Full evaluation (2026-12-12)
| Method (test period, 960 warnings each) | Right | Recalls caught | Detectable |
|---|---|---|---|
| Random: official component | 14.1% | 7.7% | 17.7% |
| Baseline A: count vs average | 18.9% | 10.2% | 23.8% |
| Baseline A2: Poisson test | 23.0% | 11.4% | 26.6% |
| Baseline B: keywords + Poisson | 19.5% | 10.4% | 24.1% |
| Official component + learned ranking | 29.0% | 15.4% | 35.1% |
| Random: issues | 19.6% | 8.7% | 20.3% |
| Issues + growth | 22.0% | 10.1% | 23.6% |
| Issues + disproportionality | 18.4% | 7.4% | 17.2% |
| **Issues + learned ranking (main)** | **28.2%** | **14.5%** | **33.7%** |
| Main + known investigations | 32.7% | 15.8% | 36.6% |
| TF-IDF issues + learned ranking | 19.3% | 9.0% | 21.0% |

- Nothing was changed after the test period was scored.
- Matching a recall to an issue by text similarity failed: recalls describe the cause, owners the
  symptom. 46,149 citations of recall numbers inside complaints link them instead (824 recalls). They
  are used for grading only. On the 197 linked test recalls the main method named the right issue
  before 13.7% of them, random warnings before 11.6%: hardly a difference.
- 50 matches read: 19 same failure, 7 related, 24 another failure of the same component.
- 20 false alarms: 12 plausible but unconfirmed, 4 confirmed later than 12 months, 4 comfort or wear.
- 20 misses: 8 that owners cannot notice, 7 with at most one complaint, 5 ranked too low.
- The labels in `data/labelled/` were made by the AI assistant and still need a human spot check.
- Not done from the blueprint: screenshots of the MLflow comparison (runs are in the local `mlflow.db`).

## Phase 10 - Dashboard (2026-12-12)
- Streamlit app with six pages. It only reads `data/artifacts` (2 MB); nothing is computed in the app.
- **Clicking through the app exposed a flaw in the evaluation.** The most severe "open" warning was about
  a car recalled days before. 305 of the 960 test warnings came when an official step already existed;
  51% of those proved right, against 18% of the new ones. A view "new warnings only" was added for all
  methods (after test scoring, without changing any method):

| Method (test period, new warnings only) | Right | Recalls caught |
|---|---|---|
| Random: issues | 11.1% | 4.0% |
| Baseline A: count vs average | 12.5% | 6.0% |
| Baseline A2: Poisson test | 13.5% | 5.8% |
| Official component + learned ranking | 20.6% | 8.2% |
| **Issues + learned ranking (main)** | **17.6%** | **7.3%** |

- Other errors found by looking at the pages: models listed under the wrong make in multi-make recalls,
  defect texts hidden behind the standard first sentence, and a crash for cars without any recall.
- `requirements.txt` now holds only the four packages the dashboard needs.

## Phase 11 - API, tests, Docker and CI (2026-12-12)
- Read-only API (FastAPI) on the same files as the dashboard: `/health`, `/alerts`, `/alerts/{id}`, `/issues/{id}`.
- 108 tests. In a clean copy with `requirements-test.txt` they first failed: `lightgbm` was missing from
  the list. On the development PC this had stayed hidden.
- GitHub Actions: ruff and pytest, and a second job that builds the Docker image and checks that the
  container answers. Docker is not installed on the development PC, so the image is only tested there.
- Python fixed to 3.12, the only version the pinned packages were tested with.

## Phase 12 - Deployment (2026-12-12)
- Live at https://recallradar.streamlit.app (Streamlit Community Cloud). Every page was opened there; the app also
  opens without a login and at phone size.
- The host runs Python 3.14, development uses 3.12. GitHub now tests the dashboard on both.
- Reading the live pages showed street addresses in about 30 of 7,099 complaint extracts. They are now masked.
- Phase 9 (optional severity model and AI briefs) was not built; a simple severity score exists since phase 7.

## Pro phase 1 - Trust and evaluation (2026-12-12)
Goal: show whether the results are luck. No method or setting was changed. Code: `pipelines/run_trust.py`.

| Step | Result |
|---|---|
| P1.1 Sensitivity | 16 variants: the lead over the best simple method is positive in 14 and clear in 11. **Conclusion: stable around the chosen budget, gone with 50 warnings a month or 5 required complaints.** |
| P1.2 Confidence ranges | Every result has a 95% range; leads also when whole makes are drawn (all warnings: 0.7 to 5.2 points) |
| P1.3 Ablation | Vehicle age and total complaints matter most (-2.0 points), then the component (-1.4). Growth (-0.3) and severity (-0.1) hardly. Without meaning-based issues: no loss. Without removing copies: +0.9 |
| P1.4 Rolling origin | Nine yearly tests: above random every year, behind the Poisson test in 2021 and 2024 |
| P1.5 Investigations | 44% of 124 caught (35-52), random on issues 37% |
| P1.6 Labelled test set | 200 complaints read by the AI assistant, blind to NHTSA's component. **The two human readers are still missing**; `tools/label_complaints.py` is ready for them |
| P1.7 Planted defects | 26% found by the main method, 96% by the growth test (5 extra complaints a month) |
| P1.8 Significance | All warnings: clear lead. New warnings only: p = 0.20 and 0.31 after Holm correction |
| P1.9 Coverage bias | Warnings follow complaints (rank correlation 0.94); the share of recalls caught does not (0.07) |
| P1.10 | `docs/model_card.md`, `docs/data_sheet.md` |

- The classifier looks better against the reader than against NHTSA's label: TF-IDF 77% instead of 73%, and NHTSA's own main component agrees
  with the reader in only 78%. So part of its "errors" are unclear labels.
- The planted defects were the most useful test. Real recalls could not show this weakness. First candidate for Pro phase 2: combine
  the ranking with the growth test.
- A crash in the first run: cars that only appear in recall letters had no total count when the letters were counted too.
- The new page first failed on the live site although all tests passed: Streamlit only notices changed files while someone has the app
  open, so the server kept an old copy of `charts.py`. The charts are now in a new file. After changing files in `app/components`, open
  the live app and check it; "Reboot app" under "Manage app" clears old copies.

## Pro phase 2 - Smarter detection (2026-12-13)
Goal: fewer false alarms, and find new kinds of problems. Code: `pipelines/run_smarter.py`, `pipelines/run_refit.py`. All numbers: `notebooks/07_smarter_detection.ipynb`.

| Step | Result |
|---|---|
| P2.1-2.4, 2.6 Better detectors | Exposure, season, negative binomial, pooling, change point: none beats the simple growth test on 2017-2021 (recalls caught 4.9 to 6.0%, all within chance) |
| P2.5 Control of accidental alarms (FDR) | No effect with 5 places a month: the fixed budget is already stricter |
| P2.7 Publicity effect | Complaints rise by about a third in the 3 months before a recall and by about half just after it |
| P2.8 Forecasts | Last year's same months are worst. Best: 12-month average adjusted for the car's other complaints |
| P2.9 Combination | 15 places for the ranking, 5 for fast growth, known problems skipped. **This is version 2** |
| P2.10 Grouping every quarter | 234 new kinds of failures, fewer complaints without a group, not more recalls (8.7% against 8.9%). Not used |
| P2.11 New models | Warnings from 2 complaints did not help on 2017-2021. The minimum stays 3 |

**Before and after (2022-2025, new warnings only)**

| | Version 1 | Version 2 |
|---|---|---|
| Recalls caught | 7.3% | 8.9% |
| Warnings that proved right | 17.6% | 16.6% |
| Planted defects found | 31% | 92% |
| Catching the same 7.3% of recalls: warnings / false alarms a month | 20 / 14 | 14 / 11 |
| ... share of new warnings that are false | 82% | 81% |

- The gain in recalls comes from skipping known problems. The growth places find planted defects, but with real recalls they prove right no more often than random.
- The official component labels with the same ranking catch more (11.0%). The groups stay because they explain what is wrong.
- **Corrected on the way:** the first rule for the number of growth places ("as many as possible within one point") chose all 20, although fewer
  warnings were right. One point is too wide here. The rule was replaced after seeing 2017-2021, before 2022-2025 was scored.
- The ideas for version 2 came from tests that had already used 2022-2025, so this test is less strict than the first one.
- New leakage tests: a refit never sees its own quarter, and later issues never change an earlier label.
- The refit first ran out of memory with eight helpers; it now loads only the columns it needs and uses three.

## Pro phase 3 - Language tools (2026-12-13)
Goal: use language models only where they measurably help. Code: `pipelines/run_ai.py`, `pipelines/run_search.py`. All numbers: `notebooks/08_language_tools.ipynb`.
Decision by the owner: no large language model. Only a small reader model (88 MB) was added. Cost: 0.

| Step | Result |
|---|---|
| P3.1 Changed copies | 84% of altered copies found, 12% by the old rule. 53 of 60 found pairs are real. 24 of 2,380 warnings would fall away; not used |
| P3.2, P3.6 Facts | Part 85%, symptom 74%, consequence 90%, speed 95% on 100 fresh complaints. No knowledge graph |
| P3.3, P3.4 Judges | The small reader model is not better than similar meaning. Not used |
| P3.5 Few examples | 16 examples per component: 0.56 against 0.37. All examples: 0.697 against 0.676, the best classifier so far |
| P3.7 Trends | Today 41 issues grow, 59 fade, 1 is new. Growing issues stay high (88%), but under half grow further |
| P3.8 Briefs | 2,380 from counts and quotes, none with a wrong fact |
| P3.9 Search | Words, meaning and reader model: 50% against 44% for words |
| P3.10, P3.12 Guards | Closed word lists, plain display, names hidden. 2 of 866,033 texts look like an instruction, both harmless |
| P3.11 Golden set | `tests/golden/ai_cases.json`, run on every push. Costs in `data/processed/ai/costs.csv` |
| P3.13-3.15 Chat, agent, MCP server | Left out: they need a large language model or add nothing to the result |

- **The first test of the facts was not honest enough.** The rules were written after reading the 100 labelled complaints, and reached 89% and 88%. On 100 new complaints, labelled
  after the rules were frozen, it was 85% and 74%. Only these numbers are reported.
- **Reading the results found two mistakes that no score showed.** Only 4 in 10 "copies" were copies, because hotline staff type every call into the same sentences. And one in
  nine quotes said nothing about the failure. Both rules were changed and checked on new examples.
- **Looking at the live page found a third one:** the typical words of one issue held the web address of a private person. Web addresses are now hidden in everything published,
  and a test checks the files.
- Search by meaning was expected to win. It lost against plain words for single complaints and won for finding the right group.
- The dashboard has no model on its server. One list of numbers per word (under 1 MB) does the search there.

## Pro phase 4 - Smarter alert ranking (2026-12-13)
Goal: test the learned ranking against the simple score and show how sure each warning is. Code: `pipelines/run_ranking.py`, `src/recallradar/alerts/confidence.py`.
All numbers: `notebooks/09_alert_ranking.ipynb`. Bench: 49,864 months in which a warning was possible (2016-2025), 11% followed by a recall or investigation.
Choices on 2017-2020, test 2022-2025, 2021 left out.

| Step | Result |
|---|---|
| P4.1 Severity model | The LightGBM ranking of phase 7, retrained identically. Extra weight on the rare positive months: one point, within chance. Not used |
| P4.2 Calibration | Step-wise (isotonic) correction, learned on years up to two years earlier. Off by 1.4 points in 2022-2025, before 3.8 |
| P4.3 SHAP | Age of the car 22%, component 22%, all complaints about the car 12%. Growth and failure volume, 60% of the simple score, carry 4% |
| P4.4 Precision in the top 20 | 2022-2025: learned 28%, simple score 13%, growth 16%, random 11%. 2017-2020: learned 15%, simple score **20%** |
| P4.5 Cost thresholds | No limit beats 20 warnings a month by more than 2%. The fixed budget stays |
| P4.6 Ranges | Venn-Abers: 0.05 points wide, wrong in 5 of 5 groups. Yearly misses (split conformal): about ±7 points, right in 19 of 20 groups |
| P4.7 In the app | Chance, range and three reasons on every warning; a chance column in the list |
| P4.8 Sister models | 650 warnings have a related warning on a sister model. It does not raise the share that proves right (15% against 17%) |

- **Done when: does the supervised model beat the rule-based score?** On 2022-2025 yes, by 15 points; on 2017-2020 no, by 5. Not reliably. A choice made
  strictly on 2017-2020 would have taken the simple score and lost badly later. Blends of both did not fix this. The warnings stay as they are.
- **Why:** the model learns which components get recalled. Air bags and steering until 2018, driver assistance and brakes later.
- **Corrected on the way:** a first version of the chance per warning would have learned from the warnings' own unknown outcomes (set to "no"). Caught
  before the first run; a test now proves that later years never change an earlier chance.
- Venn-Abers ranges only count the chance error inside the past data. The real uncertainty comes from years being different, so the range now learns from that.


## Pro phase 5 - Professional MLOps (2026-12-13)
Goal: make the pipeline update itself every month, check every new download, and stop when something looks wrong.
Code: `pipelines/run_refresh.py`, `src/recallradar/refresh.py`, `src/recallradar/ingestion/{validate,drift,download}.py`, `.github/workflows/refresh.yml`.

| Step | What was done | Result |
|---|---|---|
| P5.1 Validation | Pandera rules for the three master tables (46 rules: types, ranges, unique keys, known component groups, no personal columns) | Found 110 impossible incident dates (e.g. year 0201), now cleared. Recall numbers with letters (21V00A000) and 5-digit investigation numbers are real and allowed |
| P5.1 Versions of data | No DVC: there is no free place for 2.4 GB of raw files. Each publication records its download date, row counts and columns (`data/state/profile.json`, `data/artifacts/refresh.json`), and git keeps every version of both | |
| P5.2 Faster tables | Not needed: pandas loads 2.28 million rows in 8 s. 80% of the 3 minutes is cleaning each text in Python, which DuckDB or Polars would not speed up | |
| P5.3 Orchestration | Prefect flows: `run_all.py` (full rebuild) and `run_refresh.py` (monthly). No server, no usage data sent | |
| P5.4 Config and registry | Settings go through Hydra, so one run can change them without editing the file (`RECALLRADAR_OVERRIDES`). Each detection run puts the risk model into the MLflow registry (`recallradar-risk`, alias `current`) | |
| P5.5 Monthly refresh | GitHub Actions on the 15th: download, check, add new complaints, rebuild warnings and chances, commit the dashboard files | 5.6 minutes on this PC without the graphics card (the new complaints of a month: 6,322 read in 57 s) |
| P5.6 Drift checks | Columns of the raw files and tables, older rows still present, complaints in the newest month, text length, short texts, component mix. A fail stops the run before anything is published | On 155 past months (2014-2026): no fail, 4 warnings (April and May 2020, two shifts in the component mix) |
| P5.7 CI | New job: mypy on the monthly code and the API, bandit security scan, pip-audit of all pinned packages | No known vulnerabilities; two real points fixed (the sentence model is now pinned to an exact version) |
| P5.8 Logging | Every log line also goes to `logs/recallradar.jsonl` with the run id, stage and numbers; keys and tokens are replaced by [hidden] | |
| P5.9 API | Optional API keys (only their SHA-256 is stored), 60 requests a minute per key, 429 with Retry-After | Load test, 3,000 requests from 16 threads: 909 a second, median 11 ms, 95% under 32 ms, no errors |
| P5.10 One command | `python pipelines/run_refresh.py --download` on a fresh copy of the repository is what GitHub runs every month | |

**Does the quick monthly run give the same answer as the full rebuild?** Test: pretend the last publication was on 2026-11-10, then refresh with the
files of 2026-12-12 and compare with the full rebuild.
- With the same issue for every complaint, warnings and scores are identical (2,380 of 2,380, largest score difference 0).
- Without the graphics card, 15 of the 6,322 new complaints get a different issue (rounding). That added one series out of 41,346.
- **Found on the way:** that one extra series made the ranking retrain slightly differently and changed 33 of 2,380 *older* warnings. This would happen
  every month. Now warnings that were published stay exactly as they were, and only the new month gets new warnings.
- After that change: all 2,360 published warnings unchanged, and the 20 November warnings are the same 20 as in the full rebuild.

## Pro phase 6 - Product polish (2026-12-14)
Goal: turn the dashboard into something one can work with every month, on a phone too.
Code: `app/components/{feedback,lifecycle,your_view,report,digest,state_map,two_cars}.py`, `app/pages/{7_Digest,8_Watchlist,9_Monitoring}.py`, `src/recallradar/evaluation/states.py`.

| Step | What was done | Result |
|---|---|---|
| P6.1 Stages | Each open warning is New (newest month), Rising (3+ more complaints in the newest 3 months than before the warning), Calmer (half or fewer) or Steady; Reviewed and Dismissed are set by hand; older ones are Closed | Today: 19 new, 6 rising, 68 steady, 112 calmer, 2,174 closed |
| P6.2 Feedback | Thumbs (useful or false alarm) on each warning, kept in SQLite: the only place where the dashboard writes. Fixed table names, checked warning numbers, placeholders only | Votes appear on the Monitoring page |
| P6.3 Watchlist | Makes, models and components to follow; the Warnings page can show only these | No e-mail or chat: that needs an account and a password; the Digest page is the monthly summary instead |
| P6.4 Digest | New, rising and calmer warnings of the month, as a page and a Markdown download | |
| P6.5 Why it fired | The warning page already had signals, chance drivers and sister models; it now also shows the stage | |
| P6.6 PDF | One page per warning (fpdf2, pure Python, about 1 MB), with the disclaimer on every page | |
| P6.7 State map | 2026 complaints per state of the incident (NHTSA fills it only since 2026: 48,325 complaints, all 50 states and DC). Only totals; groups under 10 left out | The owner's state was not used, to keep the privacy promise |
| P6.8 Monitoring | Age of the data, last update, data checks, warnings per month, feedback counts, moving feedback between computers | |
| P6.9 Compare | Explore has tabs: one vehicle (up to four issues), two vehicles side by side, by state | |
| P6.10 Phone | All 11 pages checked at 375 px: no errors, nothing wider than the screen, no cut-off numbers, disclaimer on every page | Dates on the Monitoring cards were cut off; now short |

Feedback lives on the computer that runs the dashboard (`data/feedback/`, not in git). A free online database would keep it on the hosted
app too, but needs an account; the code reads `RECALLRADAR_FEEDBACK_DB` so the file can be moved.
