# Model card

RecallRadar, version 1.4, December 2026. The data: [data_sheet.md](data_sheet.md).

## What it does
Every month it raises 20 warnings: "owners of this car report this failure unusually often, and in the past such
signals were followed by a recall or an investigation".
15 places go to the learned ranking, 5 to the fastest growing problems. No warning is raised where a recall or investigation on the
same vehicle and component was announced in the 12 months before.

| Part | What it is | Learned from |
|---|---|---|
| Text embeddings | `all-MiniLM-L6-v2`, ready-made, not changed | - |
| Issues | UMAP and HDBSCAN group complaints about the same failure; 595 issues are watched | Complaints 2014-2021 |
| Ranking | LightGBM, 250 small trees, 14 features (counts, growth, severity, component, vehicle age) | Every year only from earlier years |
| Growth test | Poisson test of the last 3 months against the 12 before | - |
| Severity score | A fixed formula, not learned | - |
| Component classifier | TF-IDF and logistic regression; only compared, not used for warnings | 200,000 complaints 2014-2021 |

**Language tools (since 1.3).** They explain warnings and never decide about one.

| Part | What it is | Checked |
|---|---|---|
| Facts of a complaint | Word rules for part, symptom, speed, situation and consequence, closed word lists | 100 fresh complaints: part 85%, symptom 74%, consequence 90%, speed 95% |
| "In short" | Counts of these facts, and quotes of the most typical complaints. No generated text | All 2,380 checked automatically: 0 with a wrong count or quote |
| "Describe a problem" | 96 numbers per word, learned to imitate the embedding model | Right issue in the first ten: 62% for recall texts, 66% for one sentence of a complaint |
| New, growing, steady, fading | Share of all complaints, last 12 months against the 24 before | 88% of growing issues are still high a year later, but under half grow further |
| Reader model | `ms-marco-MiniLM-L6-v2`, ready-made | Improves the offline search; **not** better at matching recalls to issues, so not used for that |

## Meant for
Learning, and showing how an early-warning system can be tested honestly. A person who reads complaints could use the
list as a starting point for what to read first.

## Must not be used for
- deciding whether a car is safe to drive, or whether to buy it;
- ranking or accusing manufacturers;
- any automatic decision. Every warning needs a person who reads the complaints behind it;
- replacing the official recall search of [NHTSA](https://www.nhtsa.gov/recalls).

## How good it is
Replay of 2022-2025, 1,420 recalls, 960 warnings per method. Only warnings on problems without an official step count. Ranges are 95% intervals.

| | Version 2 (current) | Version 1 | Simple method | Random |
|---|---|---|---|---|
| Recalls caught before the recall | 8.9% (7.5-10.4) | 7.3% (5.9-8.6) | 7.7% | 5.4% |
| Warnings that proved right | 16.6% (14.3-19.0) | 17.6% (14.8-20.5) | 12.5% | 11.8% |
| Planted defects found (216) | 92% (88-95) | 31% (25-37) | - | - |

Version 2 is ahead of version 1 and of random (p below 0.001, Holm correction). Ahead of the simple method by 1.2 points, which **may be chance**
(p = 0.27). Official component labels with the same ranking catch more (11.0%, p = 0.05). The settings were chosen on 2017-2021, but the ideas came from tests that had already used the later years.

"Caught" means a warning on the same vehicle and component in the 12 months before. In 50 cases of version 1 read one by one,
only 38% of the warnings were about the failure that was recalled.

## Chance per warning (since 1.4)
Each warning shows the chance that a recall or investigation on the same car and component follows within 12 months. It is the learned ranking's score,
corrected step-wise (isotonic) with years whose outcome was already known. The range comes from how far such chances were off in earlier years (split conformal, 90%).

| Check (2022-2025) | Result |
|---|---|
| Gap between stated chance and what happened | 1.4 points on average (3.8 before the correction) |
| Truth inside the range | 19 of 20 groups (aim: 18) |
| Learned ranking against the simple 0-100 score, top 20 a month | 28% against 13% right; but 15% against 20% in 2017-2020 |
| Thresholds from the cost of a miss | no better than 20 warnings a month |

## Are the results luck? (checks of version 1)
| Check | Result |
|---|---|
| **Settings** (16 variants) | Ahead of the best simple method in 14, clearly (range above zero) in 11. **Not ahead** with 50 warnings a month or when 5 complaints are required. |
| **Years** (2018-2026, each scored by a model that only knew earlier years) | Ahead of random in all 9 years. Behind the Poisson test in 2021 (6.7% against 9.7%) and slightly behind it in 2024 (11.7% against 12.0%). |
| **Several comparisons at once** (McNemar test, Holm correction) | All warnings: ahead of both simple methods (p below 0.01). New warnings only: **may be chance** (p = 0.20 and 0.31). Ahead of random in both (p below 0.001). |
| **Investigations instead of recalls** | 44% caught, but random warnings on the same issues catch 37%. The ranges overlap. |
| **Official component labels with the same ranking** | No difference on recalls (p = 0.47). |

## Failure modes
1. **Most warnings are false alarms:** five in six. The 5 growth places find artificial defects (5 extra complaints a month for 6 months),
   but with real recalls only 12% of them prove right, as many as random warnings. The ranking alone has learned which kinds of cars and
   parts usually get recalled, and gives little weight to growth.
2. **It is blind where nobody complains.** Not one of the 676 recalls with fewer than 3 complaints in the year before was caught. With
   30 or more complaints it was 65%.
3. **It is blind for parts owners cannot judge:** seats and wheels 0%, seat belts 2%, suspension 2%.
4. **It is silent about known problems.** A second, different failure on a vehicle and component with a recent recall gets no warning for a year.
5. **New kinds of failures have no group.** Issues were learned until 2021. The share of complaints that fits no issue
   grew from 11% in 2022 to 17% in 2026. Grouping again every quarter lowers it to 10% and found 234 new kinds of failures, but did not
   catch more recalls (8.7%), so it is not used for the warnings.

6. **Facts are counted by word rules.** One in four symptoms and one in seven parts is wrong or missing, so "8 of 11" is an estimate.
7. **The search always answers.** For a problem without a matching issue it shows the closest ones, which may not fit.

8. **The chances hardly separate warnings.** Almost all lie between 10% and 20%; a warning with 18% is not clearly better than one with 13%.
9. **The learned ranking follows recent recall fashions.** It gives most weight to the component and the age of the car. When the parts that get
   recalled change (air bags until about 2018, driver assistance later), it falls behind the simple score for some years.

## Fairness
Makes with more complaints get more warnings, almost in proportion (rank correlation 0.94). Per 1,000 complaints, the makes with the
fewest complaints get 2.7 warnings and those with the most 4.5. The share of recalls caught shows no such trend
(17% against 18%). So **the number of warnings says how much people complain, not how good a car is**.

## What was not checked by a person
All hand labels were made by an AI assistant, see the [data sheet](data_sheet.md). Until people have added theirs, treat the
38% above and the label results as provisional.

## Upkeep
Since version 1.5 the data is updated on the 15th of every month by GitHub Actions (`pipelines/run_refresh.py`):
- The issues stay as they were found on 2014-2021; new complaints join the nearest one or stay unassigned. The share that fits no issue is worth
  watching; when it keeps growing, run the full rebuild (`python pipelines/run_all.py`), which also finds issues again.
- The ranking is retrained every month on everything known by then, and each version is kept in the MLflow model registry (`recallradar-risk`).
- Published warnings never change. Without this, one new series moved 33 of 2,380 older warnings in a test.
- 46 table rules and the drift checks stop the update when the files change shape, lose older rows, or the newest month looks unusual
  (limits set so that none of the 155 months from 2014 to 2026 would have failed).
