# Data dictionary: the columns we keep and why

Source: NHTSA flat files (tab-delimited, no header row, dates as YYYYMMDD) and their
dictionaries `CMPL.txt`, `RCL.txt`, `INV.txt`, read on 2026-12-12.

## Complaints (`FLAT_CMPL.zip`, dictionary updated 2026-04-30)
| Field | NHTSA name | Our column | Why we keep it |
|---|---|---|---|
| 1 | CMPLID | complaint_id | Unique row ID |
| 2 | ODINO | odi_no | One complaint can repeat for several components: needed to count it once |
| 4, 5, 6 | MAKETXT, MODELTXT, YEARTXT | make, model, model_year | The vehicle being monitored (9999 = unknown year) |
| 7, 9 | CRASH, FIRE | crash, fire | Severity |
| 8 | FAILDATE | incident_date | Context only, never used for alerts |
| 10, 11 | INJURED, DEATHS | injured, deaths | Severity |
| 12 | COMPDESC | component_raw | Official component label |
| 17 | LDATE | received_date | **The only date alerts may use** |
| 20 | CDESCR | text | The complaint itself (up to 2048 characters) |
| 46 | PROD_TYPE | product_type | Keep vehicles only |

Dropped on purpose (personal or not needed): VIN, city, state, dealer name and contact,
purchase date, mileage, police report, tire and seat fields, and the fields added on 2026-04-30:
state of incident and **vehicle operator name** (field 51, a personal name).

## Recalls (`FLAT_RCL_PRE_2010.zip` + `FLAT_RCL_POST_2010.zip`, dictionary May 2025)
The single `FLAT_RCL.zip` named in the blueprint no longer exists; it is now two files.

| Field | NHTSA name | Our column | Why we keep it |
|---|---|---|---|
| 2 | CAMPNO | campaign_no | Recall number |
| 3, 4, 5 | MAKETXT, MODELTXT, YEARTXT | make, model, model_year | One row per model year; we turn them into year_from / year_to |
| 7 | COMPNAME | component_raw | Component |
| 11 | RCLTYPECD | recall_type | Keep vehicles only |
| 12 | POTAFF | units_affected | Size of the recall |
| 14 | INFLUENCED_BY | influenced_by | Started by the maker or by NHTSA |
| 16 | RCDATE | recall_date | Date NHTSA received the defect report: the recall date for lead time |
| 20 | DESC_DEFECT | defect_text | Matched against issue texts |

## Investigations (`FLAT_INV.zip`, dictionary September 2023)
| Field | NHTSA name | Our column | Why we keep it |
|---|---|---|---|
| 1 | NHTSA ACTION NUMBER | investigation_id | ID |
| 2, 3, 4 | MAKE, MODEL, YEAR | make, model, model_year | Vehicle |
| 5 | COMPNAME | component_raw | Component |
| 7 | ODATE | open_date | Second milestone besides the recall date |
| 9 | CAMPNO | campaign_no | Link to the recall it led to, if any |
