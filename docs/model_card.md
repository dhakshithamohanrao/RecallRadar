# Model card

RecallRadar, version 1.1, December 2026. The data: [data_sheet.md](data_sheet.md).

## What it does
Every month it raises 20 warnings: "owners of this car report this failure unusually often, and in the past such
signals were followed by a recall or an investigation".

| Part | What it is | Learned from |
|---|---|---|
| Text embeddings | `all-MiniLM-L6-v2`, ready-made, not changed | - |
| Issues | UMAP and HDBSCAN group complaints about the same failure; 595 issues are watched | Complaints 2014-2021 |
| Ranking | LightGBM, 250 small trees, 14 features (counts, growth, severity, component, vehicle age) | Every year only from earlier years |
| Severity score | A fixed formula, not learned | - |
| Component classifier | TF-IDF and logistic regression; only compared, not used for warnings | 200,000 complaints 2014-2021 |

## Meant for
Learning, and showing how an early-warning system can be tested honestly. A person who reads complaints could use the
list as a starting point for what to read first.

## Must not be used for
- deciding whether a car is safe to drive, or whether to buy it;
- ranking or accusing manufacturers;
- any automatic decision. Every warning needs a person who reads the complaints behind it;
- replacing the official recall search of [NHTSA](https://www.nhtsa.gov/recalls).

## How good it is
Replay of 2022-2025, 1,420 recalls, 960 warnings per method. Ranges are 95% intervals.

| | Main method | Best simple method | Random |
|---|---|---|---|
| Recalls caught before the recall | 14.5% (12.6-16.2) | 11.4% | 8.7% |
| Warnings that proved right | 28.2% (25.3-31.1) | 23.0% | 19.6% |
| Recalls caught, new warnings only | 7.3% (5.9-8.6) | 6.0% | 4.0% |
| Investigations caught (124) | 44% (35-52) | 34% | 37% |

"Caught" means a warning on the same vehicle and component in the 12 months before. In 50 cases read one by one,
only 38% of the warnings were about the failure that was recalled.

## Are the results luck?
| Check | Result |
|---|---|
| **Settings** (16 variants) | Ahead of the best simple method in 14, clearly (range above zero) in 11. **Not ahead** with 50 warnings a month or when 5 complaints are required. |
| **Years** (2018-2026, each scored by a model that only knew earlier years) | Ahead of random in all 9 years. Behind the Poisson test in 2021 (6.7% against 9.7%) and slightly behind it in 2024 (11.7% against 12.0%). |
| **Several comparisons at once** (McNemar test, Holm correction) | All warnings: ahead of both simple methods (p below 0.01). New warnings only: **may be chance** (p = 0.20 and 0.31). Ahead of random in both (p below 0.001). |
| **Investigations instead of recalls** | 44% caught, but random warnings on the same issues catch 37%. The ranges overlap. |
| **Official component labels with the same ranking** | No difference on recalls (p = 0.47). |

## Failure modes
1. **It overlooks clear new problems.** Artificial defects were planted on quiet issues: 5 extra complaints a month for 6
   months. The ranking found 26% of them within a year, random warnings 41%, a plain growth test on the same issues 96%. The ranking has learned which
   kinds of cars and parts usually get recalled, and gives little weight to growth. Taking the growth features out
   changes almost nothing (-0.3 points).
2. **It is blind where nobody complains.** Not one of the 676 recalls with fewer than 3 complaints in the year before was caught. With
   30 or more complaints it was 65%.
3. **It is blind for parts owners cannot judge:** seats and wheels 0%, seat belts 2%, suspension 2%.
4. **It repeats known problems.** A third of the warnings concern a vehicle and component with a recall or investigation in
   the year before.
5. **New kinds of failures need a refit.** Issues were learned until 2021. The share of complaints that fits no issue
   grew from 11% in 2022 to 17% in 2026.

## Fairness
Makes with more complaints get more warnings, almost in proportion (rank correlation 0.94). Per 1,000 complaints, the makes with the
fewest complaints get 2.7 warnings and those with the most 4.5. The share of recalls caught shows no such trend
(17% against 18%). So **the number of warnings says how much people complain, not how good a car is**.

## What was not checked by a person
All hand labels were made by an AI assistant, see the [data sheet](data_sheet.md). Until people have added theirs, treat the
38% above and the label results as provisional.

## Upkeep
The data was downloaded once, on 2026-12-12. Nothing is updated automatically. To refresh: download the files again, change
`scope.received_to` and `series.last_month` in `config/config.yaml`, and run `python pipelines/run_all.py`.
