"""Tests of the naming and post code rules, and of the explorer data.

Run them in a notebook next to this file, after "%pip install folium pytest":

    import pytest
    pytest.main(["-q", "-p", "no:cacheprovider", "test_polish_places.py"])
"""
import pandas as pd
import pytest

import polish_places as pp
from name_explorer_app.explorer_page import compact

COLUMNS = ["simc", "name", "place_type", "gmina", "powiat", "voivodeship", "teryt", "gmina_adjective", "genitive"]


def name_places(rows, residents):
    """{SIMC id: proposed name} for (simc, name, place_type, gmina, powiat, voivodeship, teryt, gmina_adjective)."""
    places = pd.DataFrame([(*row, None) for row in rows], columns=COLUMNS)
    cities = places[places["place_type"] == "miasto"]
    city_names = pd.DataFrame({
        "teryt": cities["teryt"], "population": pd.array([1000] * len(cities), "Int64"),
        "proposed_name": cities["name"], "name_basis": "current name",
    })
    register = pd.DataFrame({"NAZWA": places["name"]})
    named = pp.name_villages(places, city_names, pd.Series(residents), register, 2025)
    return named.set_index("simc")["proposed_name"].to_dict()


@pytest.mark.parametrize(("name", "adjective", "genitive", "expected"), [
    ("Oleśnica", "Świętokrzyskie", None, "Oleśnica Świętokrzyska"),
    ("Olsztyn", "Śląskie", None, "Olsztyn Śląski"),
    ("Adamowo", "joniecki", None, "Adamowo Jonieckie"),
    ("Nowa Wieś", "błoński", None, "Nowa Wieś Błońska"),
    ("Nowy Świat", "opolski", None, "Nowy Świat Opolski"),
    ("Kąty", "wrocławski", None, "Kąty Wrocławskie"),
    ("Gać", "lubelski", "Gaci", "Gać Lubelska"),
    ("Mazury", "Warmińsko-mazurskie", None, "Mazury Warmińsko-Mazurskie"),
    ("Olsztyn", "Olsztyn", None, None),  # a powiat named after its city is not an adjective
])
def test_adjective_agrees_with_the_name(name, adjective, genitive, expected):
    assert pp.with_adjective(name, adjective, genitive) == expected


@pytest.mark.parametrize(("name", "proposed", "expected"), [
    ("Wielkopole", "Wielkopole Wielkopolskie", True),
    ("Lipno", "Lipno Lipnowskie", True),
    ("Lipno", "Lipno Kujawsko-Pomorskie", False),
    ("Zawada", "Zawada Pilska", False),
    ("Zawada", None, False),
])
def test_repetitive_names_are_recognised(name, proposed, expected):
    assert pp._is_repetitive(name, proposed) is expected


def test_city_keeps_its_name_before_a_bigger_village():
    named = name_places([
        ("1", "Tarnów", "miasto", "Tarnów", "Tarnów", "Małopolskie", "1263011", None),
        ("2", "Tarnów", "wieś", "Ząbkowice Śląskie", "ząbkowicki", "Dolnośląskie", "0224065", "ząbkowicki"),
    ], {"2": 5000})
    assert named == {"1": "Tarnów", "2": "Tarnów Dolnośląski"}


def test_powiat_is_used_when_the_voivodeship_is_not_enough():
    named = name_places([
        ("1", "Zawada", "wieś", "Turawa", "opolski", "Opolskie", "1609132", "turawski"),
        ("2", "Zawada", "wieś", "Szydłowo", "pilski", "Wielkopolskie", "3019072", "szydłowski"),
        ("3", "Zawada", "wieś", "Krobia", "gostyński", "Wielkopolskie", "3004035", "krobski"),
    ], {"1": 900, "2": 800, "3": 700})
    assert named == {"1": "Zawada", "2": "Zawada Pilska", "3": "Zawada Gostyńska"}


def test_settlement_never_changes_the_name_of_a_village():
    villages = [
        ("1", "Chodów", "wieś", "Siedlce", "siedlecki", "Mazowieckie", "1426082", "siedlecki"),
        ("2", "Chodów", "wieś", "Charsznica", "miechowski", "Małopolskie", "1208012", "charsznicki"),
    ]
    settlement = ("3", "Chodów", "osada", "Bochnia", "bocheński", "Małopolskie", "1201022", "bocheński")
    residents = {"1": 1286, "2": 415, "3": 9999}
    alone, together = name_places(villages, residents), name_places([*villages, settlement], residents)
    assert {simc: together[simc] for simc in alone} == alone == {"1": "Chodów", "2": "Chodów Małopolski"}
    assert together["3"] == "Chodów Bocheński"


@pytest.mark.parametrize("names", [["Zawada", "Zawada"], ["Zawada", None], ["Zawada", "Adamowo (gm. Joniec)"]])
def test_unusable_names_stop_the_save(names):
    with pytest.raises(ValueError):
        pp.check_names(pd.DataFrame({"proposed_name": names}))


def test_post_codes():
    places = pd.DataFrame([
        ("1", "Żywiec", "miasto", "Żywiec", "2417011"), ("2", "Bralin", "wieś", "Kalisz Pomorski", "3203035"),
        ("3", "Giebułtów", "wieś", "Żywiec", "2417012"), ("4", "Nigdzie", "wieś", "Kalisz Pomorski", "3203035"),
    ], columns=["simc", "name", "place_type", "gmina", "teryt"])
    prng = pd.DataFrame({"lat": [49.68, 53.30, 49.70, 53.31], "lon": [19.20, 15.90, 19.22, 15.95]}, index=list("1234"))
    codes = pd.DataFrame([("1", "34-300", 500), ("2", "34-300", 4), ("3", "34-300", 30)], columns=["simc", "post_code", "addresses"])
    geonames = pd.DataFrame([("78-540", "Bralin", "320303")], columns=["post_code", "name", "gmina_id"])
    offices = pd.DataFrame(columns=["post_code", "town"])
    result = pp.add_post_codes(places, codes, offices, geonames, prng).set_index("simc")
    assert result.loc["2", ["post_code", "post_code_source"]].tolist() == ["78-540", "GeoNames"]  # 34-300 is 450 km away
    assert result.loc["3", ["post_code", "post_office", "post_office_basis"]].tolist() == ["34-300", "Żywiec", "city"]
    assert result.loc["4", ["post_code", "post_office"]].isna().all()


def test_explorer_stores_shared_texts_once():
    place = ("powiat", "Wielkopolskie", "pilski", "Szydłowo", 769, 2021, 53.1234567, 16.7, "0530092", "64-930", 1)
    gminas, names = compact([("Zawada", "Zawada Pilska", *place), ("Zawadka", "Zawadka", *place[:6], None, None, *place[8:])])
    assert gminas == [("Szydłowo", "pilski", "Wielkopolskie")]
    assert names[0] == ["Zawada", [["Zawada Pilska", 2, 0, 769, 2021, 53.12346, 16.7, "0530092", "64-930", 1]]]
    assert names[1][1][0][0] == 0 and names[1][1][0][5:7] == [None, None]
