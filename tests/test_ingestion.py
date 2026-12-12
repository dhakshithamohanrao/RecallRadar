import pandas as pd
import pytest

from recallradar.ingestion.load_complaints import COLUMNS
from recallradar.ingestion.load_recalls import year_ranges
from recallradar.ingestion.raw_files import parse_dates, parse_years, read_flat
from recallradar.preprocessing.clean_text import (
    clean_text,
    is_english,
    is_recall_notice,
    mentions_campaign,
)
from recallradar.preprocessing.component_groups import component_group, primary_and_all
from recallradar.preprocessing.dedupe import flag_duplicates
from recallradar.preprocessing.normalise_entities import normalise_make, normalise_model


def test_dates_and_years():
    d = parse_dates(pd.Series(["20240131", "20241399", "", "2024"]))
    assert d[0] == pd.Timestamp("2024-01-31") and d[1:].isna().all()
    y = parse_years(pd.Series(["2019", "9999", "", "1899"]))
    assert y[0] == 2019 and y[1:].isna().all()


def test_read_flat_keeps_quotes_and_short_rows(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text('1\tsays "stop\tb\n2\n', encoding="utf-8")
    df = read_flat(f, 3, {1: "id", 2: "text"})
    assert df.loc[0, "text"] == 'says "stop' and df.loc[1, "text"] == ""


def test_personal_fields_are_never_loaded():
    assert not {13, 14, 15, 41, 42, 43, 44, 45, 51} & set(COLUMNS)


def test_recall_year_range():
    df = pd.DataFrame({"campaign_no": ["A"] * 3, "make": ["FORD"] * 3, "model": ["EDGE"] * 3,
                       "model_year": pd.array([2018, 2015, None], dtype="Int64"),
                       "component_group": ["Steering", "Brakes", "Brakes"], "x": [1, 1, 1]})
    r = year_ranges(df, ["campaign_no", "make", "model"], ["x"]).iloc[0]
    assert (r.year_from, r.year_to, r.component_groups) == (2015, 2018, "Brakes|Steering")


@pytest.mark.parametrize("make, model, expected", [
    ("FORD", "F-250 SD", "F-250"), ("FORD", "redundant F-350", "F-350"), ("FORD", "F-150", "F-150"),
    ("FORD", "ESCAPE HYBRID", "ESCAPE"), ("FORD", "MUSTANG MACH E", "MUSTANG MACH E"),
    ("FORD", "BRONCO SPORT", "BRONCO SPORT"), ("CHEVROLET", "SILVERADO 1500", "SILVERADO 1500"),
    ("BMW", "328I", "3 SERIES"), ("BMW", "X5 SAV", "X5"), ("BMW", "540I XDRIVE", "5 SERIES"),
    ("MERCEDES-BENZ", "C 300", "C CLASS"), ("MERCEDES-BENZ", "C300", "C CLASS"),
    ("MERCEDES-BENZ", "AMG GLC63 S E 4MATIC+ COUPE", "GLC"), ("LEXUS", "RX 350", "RX"),
    ("TESLA", "MODEL 3", "MODEL 3")])
def test_model_families(make, model, expected):
    assert normalise_model(make, model) == expected


def test_make_alias():
    assert normalise_make(" mercedes  benz ") == "MERCEDES-BENZ"


@pytest.mark.parametrize("raw, group", [
    ("ENGINE AND ENGINE COOLING:COOLING SYSTEM", "Engine and cooling"), ("ENGINE", "Engine and cooling"),
    ("ELECTRICAL SYSTEM:BATTERY", "Electrical system"), ("SERVICE BRAKES, HYDRAULIC", "Brakes"),
    ("POWER TRAIN:AUTOMATIC TRANSMISSION:LEVER AND LINKAGE", "Transmission and driveline"),
    ("SEATS", "Seats"), ("SEAT BELTS:FRONT", "Seat belts"), ("UNKNOWN OR OTHER", "Other"), ("", "Other")])
def test_component_groups(raw, group):
    assert component_group(raw) == group


def test_primary_component_skips_other():
    assert primary_and_all(["Other", "Steering", "Brakes", "Steering"]) == ("Steering", "Steering|Brakes")
    assert primary_and_all(["Other"]) == ("Other", "Other")


def test_clean_text_removes_personal_data_and_markers():
    t = clean_text("TL* Call me at 555-123-4567 or joe@mail.com, VIN 1FTFW1ET5DFC10312 on [XXX]  now. *TR")
    assert t == "Call me at [phone] or [email], VIN [vin] on now."


def test_clean_text_keeps_the_symptom():
    s = "Steering locked up at 60 MPH."
    assert clean_text(s) == s


@pytest.mark.parametrize("text, notice", [
    ("The contact received notification of NHTSA Campaign Number: 21V054000", True),
    ("The part to do the recall repair was unavailable.", True),
    ("The door would not latch. The VIN was not included in NHTSA Campaign Number: 16V475000.", False),
    ("There is a recall but the part is not available.", True),
    ("I received a recall notice in March", True),
    ("Engine stalled. There should be a recall on this.", False),
    ("Steering wheel locked while driving", False)])
def test_recall_notices(text, notice):
    assert is_recall_notice(text) is notice


def test_campaign_mentions_are_kept_apart():
    t = "The door would not latch. The VIN was not included in NHTSA Campaign Number: 16V475000."
    assert mentions_campaign(t) and not mentions_campaign("The door would not latch.")


def test_language_check():
    assert is_english("The car stalled on the highway")
    assert not is_english("El carro se apaga cuando voy por la carretera y no frena")


def test_duplicates_only_look_back():
    text = "the steering wheel locked while I was driving on the highway yesterday"
    df = pd.DataFrame({"odi_no": ["1", "2", "3"], "make": "FORD", "text": [text, text.upper() + "!", text],
                       "received_date": pd.to_datetime(["2020-01-01", "2020-01-04", "2020-06-01"])})
    assert flag_duplicates(df).tolist() == [False, True, False]
