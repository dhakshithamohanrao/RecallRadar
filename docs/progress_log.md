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
