# Data sheet

What the data is, where it has gaps, and what it must not be used for. Columns one by one:
[data_dictionary.md](data_dictionary.md). The model: [model_card.md](model_card.md).

## What it is
| | Complaints | Recalls | Investigations |
|---|---|---|---|
| Written by | Car owners, police, dealers, or the NHTSA hotline on their behalf | Manufacturers, reported to NHTSA | NHTSA |
| Used here | 866,033 | 4,337 | 373 |
| Period | 2013-01-01 to 2026-12-10 | 2013-01-02 to 2026-11-30 | 2013-02-04 to 2026-12-01 |
| Role | The signal | The answer key | Second answer key |

Source: the public files of the US National Highway Traffic Safety Administration (NHTSA), downloaded on
2026-12-12 from `https://static.nhtsa.gov/odi/ffdd/`. Only vehicles, and only the 25 makes with the most
complaints (about 93% of all complaints since 2013). NHTSA has no part in this project.

## What was changed
- One complaint can appear once per component. These rows were joined into one.
- Make and model names were unified, component names were mapped to 19 groups (`config/components.yaml`).
- Not counted towards warnings: 8.1% recall letters and waiting for recall parts, 0.3% copies of the same
  text, 0.5% texts too short to read. They stay in the table with a flag.
- Dates: only the day NHTSA **received** a complaint is used. Half of the complaints arrive within 15 days of
  the incident, but one in ten takes 420 days or more. 110 incident dates were impossible (before 1950, such as the year 0201,
  or after the complaint) and are left empty.
- Every table is checked against 46 rules (`src/recallradar/ingestion/validate.py`) and each monthly download against the last one
  (`src/recallradar/ingestion/drift.py`).

## Known gaps and distortions
- **Not verified.** Anyone can file a complaint. It can be wrong, exaggerated or about poor maintenance.
- **Not a sample of all cars.** Popular cars, older cars and cars in the news get more complaints. Most owners
  with a defect never file one. The number of cars on the road is not in the data, so complaints cannot be
  turned into failure rates.
- **Publicity changes behaviour.** Owners file more after a recall is announced: 12% of the texts mention a recall
  number.
- **The component is chosen by the person who files.** In 200 complaints read without seeing it, the main
  component agreed with the reader in 78% (95% range 72 to 84%), and any of the ticked components in 90%.
- **Most recalls cannot be seen here.** 413 of the 1,420 test recalls had no complaint at all on that vehicle and
  component in the year before, and another 263 had one or two.
- **The answer key is incomplete.** A warning without a recall can still be a real defect.
- **US only, and only English texts in practice.**
- 2026 is not complete.

## Personal data
The columns with vehicle identification numbers, towns, the owner's state, dealers and the name of the vehicle operator are never
loaded. The state of the incident is only counted per state, year and component (groups under 10 complaints left out) for the
state map; it is never kept next to a complaint. Phone numbers, email addresses and street addresses inside the texts are masked when they are
recognised. In everything that is published, web addresses and names of people are hidden too (about 350 of 100,000 complaints contain one that is recognised; 150 published quotes were read and held none). No filter finds everything, so a text can still name a place or a first name.

Published in this repository: short extracts (up to 240 characters) of the complaints behind each warning, and the
first 800 characters of the 200 complaints in the labelled test set. The full data is not redistributed.

## Labels made in this project (`data/labelled/`)
| File | Content | Read by |
|---|---|---|
| `cluster_validation.csv` | Does each of 100 issues describe one failure? | AI assistant |
| `match_check.csv` | Is the warning about the failure of the recall? 50 cases | AI assistant |
| `error_reasons.csv` | Why 20 false alarms and 20 misses happened | AI assistant |
| `test_set.csv` | 200 random complaints received 2022-2025, without NHTSA's component | - |
| `labels_ai_assistant.csv` | Failed component of these 200, and whether a failure is described | AI assistant |
| `extraction_labels.csv` | Part, symptom, speed, situation and consequence in these 200; 100 to tune the rules, 100 to test them | AI assistant |
| `ai_hand_checks.csv` | How many found copies and published quotes were right | AI assistant |

**No person has checked these labels yet.** They must not be called "human-labelled". Two people can add their own
with `streamlit run tools/label_complaints.py`; `python pipelines/run_label_check.py` then reports how well
the readers agree.

## Do not use it to
- rank manufacturers or models, or claim that one is safer than another;
- decide whether a certain car is safe. For that, check the car's own number at
  [nhtsa.gov/recalls](https://www.nhtsa.gov/recalls);
- identify the people who wrote the complaints.
