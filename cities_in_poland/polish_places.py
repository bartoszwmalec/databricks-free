"""Unique names for Polish cities and villages, for the KTS_GUS_GOV_PL_Cities notebook.

    from polish_places import load_prng, name_cities, name_villages, render_name_map

    render_name_map("Nowa Wieś", place_names, prng)   # every place with that name on OpenStreetMap

Sources: KTS and SIMC (GUS registers), BDL (GUS population API) and PRNG (official adjectives, genitives, coordinates).
Post codes: OpenStreetMap contributors (ODbL) and GeoNames (CC BY 4.0).
Each one is downloaded once into the volume folder passed as volume_dir and read from there afterwards.
"""
import difflib
import html
import json
import os
import re
import sys
import tempfile
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import folium
import pandas as pd
import requests
from branca.element import MacroElement
from databricks.sdk.runtime import dbutils, displayHTML, spark
from jinja2 import Template
from pyspark.sql import functions as F

# The map legend and the voivodeship borders come from the helper of the unmarked police car notebook
_HELPER_DIR = str(Path(__file__).resolve().parent.parent / "undercover_cars")
if _HELPER_DIR not in sys.path:
    sys.path.append(_HELPER_DIR)
from road_maps import Legend, load_areas  # noqa: E402

OSM_EXTRACT = "https://download.geofabrik.de/europe/poland-latest.osm.pbf"
GEONAMES_ZIP = "https://download.geonames.org/export/zip/PL.zip"
POST_CODE = re.compile(r"\d\d-\d\d\d")
MAX_CODE_KM = 25  # a post code used further away from its other addresses is a typing error
OTHER_CARRIERS = re.compile("inpost|orlen|dpd|dhl|gls")

KTS_HEADER_ROWS = 3   # "KTS n" row, level description row, Kod/Nazwa/Nazwa dodatkowa row
KTS_LAST_COLUMN = "R"  # 6 levels x 3 columns = A:R

BDL_API = "https://bdl.stat.gov.pl/api/v1/data"
BDL_POPULATION = 72305       # total population (persons), gmina level
BDL_RESIDENTS = 1722846      # residents by statistical locality, total, 2021 census
CENSUS_YEAR = 2021
SECONDS_PER_REQUEST = 9.2    # stays just under the anonymous limit of 100 requests per 15 minutes

SIMC_PAGE = ("https://eteryt.stat.gov.pl/eTeryt/rejestr_teryt/udostepnianie_danych/baza_teryt/"
             "uzytkownicy_indywidualni/pobieranie/pliki_pelne.aspx")
SIMC_FILE = re.compile(r"SIMC_Statystyczny_\d{4}-\d{2}-\d{2}\.zip")
PRNG_URL = ("https://api.dane.gov.pl/resources/30102,"
            "panstwowy-rejestr-nazw-geograficznych-miejscowosci-format-xlsx/file")

ENRICH_TOKENS = ("area", "population", "ludn", "powierz")

# Fallback for names without a genitive form: first words that are feminine despite ending in a consonant
FEMININE = {"Łódź", "Bydgoszcz", "Czeladź", "Sól", "Narew"}
FEMININE_ENDINGS = ("a", "wieś", "Wieś", "goszcz")

BASIS_COLORS = {"current name": "#d93025", "voivodeship": "#1a73e8", "powiat": "#188038", "gmina": "#9334e6"}
BORDER_STYLE = {"color": "#444", "weight": 1.5, "dashArray": "6 4", "fillOpacity": 0}


# ---------------------------------------------------------------- KTS file

def latest_kts_file(volume_dir):
    """Newest file whose NAME starts with "kts_" (the volume itself is called "kts_...")."""
    files = [f for f in dbutils.fs.ls(volume_dir) if f.name.lower().startswith("kts_")]
    if not files:
        raise FileNotFoundError(f"No files starting with 'kts_' found in {volume_dir}")
    return max(files, key=lambda f: f.modificationTime)


def list_sheets(path):
    rows = spark.read.format("excel").option("operation", "listSheets").load(path).collect()
    return [r["sheetName"] for r in rows]


def latest_kts_sheet(sheet_names):
    """The "KTS ####" sheet with the highest year."""
    years = {s: int(m.group(1)) for s in sheet_names if (m := re.search(r"KTS\s*(\d{4})", s))}
    if not years:
        raise ValueError('No sheets matching "KTS ####" were found.')
    return max(years, key=years.get)


def _leaf_name(text):
    """Bilingual header cell -> column suffix."""
    t = " ".join((text or "").lower().split())  # also collapses the in-cell line break
    if t.startswith("nazwa dodatkowa"):
        return "CLASS"
    if t.startswith("nazwa"):
        return "NAME"
    if t.startswith("kod"):
        return "CODE"
    raise ValueError(f"Unmapped header cell: {text!r}")


def read_kts(path, sheet, last_row):
    """The sheet as a pandas DataFrame with columns KTS_1_CODE, KTS_1_NAME, KTS_1_CLASS, KTS_2_CODE, ..."""
    raw = (
        spark.read.format("excel")
        .option("headerRows", 0)
        .option("dataAddress", f"{sheet}!A1:{KTS_LAST_COLUMN}{last_row}")
        .load(path)
        .toPandas()
    )
    if len(raw) >= last_row and raw.iloc[-1].notna().any():
        raise ValueError(f"Data reaches row {last_row}; increase KTS_LAST_ROW so nothing is cut off.")

    levels = raw.iloc[0].ffill()  # merged "KTS n" cells
    leaves = raw.iloc[KTS_HEADER_ROWS - 1]
    names = [re.sub(r"\s+", "_", level.strip()) + "_" + _leaf_name(leaf) for level, leaf in zip(levels, leaves)]
    body = raw.iloc[KTS_HEADER_ROWS:].set_axis(names, axis=1)
    return body.mask(body.eq("")).dropna(how="all")


def fill_parent_levels(body):
    """Fill down levels KTS 1-5 only.

    KTS 6 is the row's own level: rows without it are parent headers, and filling them would attach the previous
    gmina to the wrong powiat.
    """
    filled = body.copy()
    parents = [c for c in filled.columns if not c.startswith("KTS_6_")]
    filled[parents] = filled[parents].ffill()
    return filled


def select_cities(filled, city_classes):
    # Collapse whitespace before comparing: Warszawa's class contains a line break in the source file
    kts6_class = filled["KTS_6_CLASS"].str.split().str.join(" ")
    return filled[kts6_class.isin(city_classes)].drop_duplicates()


# ---------------------------------------------------------------- enrichment files and historical regions

def _read_table(path):
    """Load an Excel / CSV file with a header row; None for other file types."""
    ext = path.rsplit(".", 1)[-1].lower()
    if ext in ("xls", "xlsx"):
        return spark.read.format("excel").option("headerRows", 1).load(path)
    if ext == "csv":
        return spark.read.option("header", True).option("inferSchema", True).csv(path)
    return None


def _prepare_enrichment(src):
    """Return (KTS column to join on, DataFrame[join_key, area_km2, population]), or None if unusable."""
    def find(*tokens):
        return next((c for c in src.columns if any(t in c.lower() for t in tokens)), None)

    code, name = find("kod", "code"), find("nazwa", "name")
    values = {"area_km2": find("powierz", "area"), "population": find("ludn", "popul")}
    values = {new: old for new, old in values.items() if old}
    if not (code or name) or not values:
        return None

    # City names are not unique in KTS, so a code is always preferred over a name
    prepared = src.select(
        F.upper(F.trim(src[code or name].cast("string"))).alias("join_key"),
        *[src[old].alias(new) for new, old in values.items()],
    ).dropDuplicates(["join_key"])
    return ("KTS_6_CODE" if code else "KTS_6_NAME"), prepared


def join_enrichment_files(df, volume_dir):
    """Join area / population files from the volume, if there are any. The newest file wins."""
    files = [f for f in dbutils.fs.ls(volume_dir) if any(t in f.name.lower() for t in ENRICH_TOKENS)]
    if not files:
        print(f"No enrichment files found in {volume_dir}.")
        print("Upload area/population files to the volume or use the API template below.")

    for f in sorted(files, key=lambda f: f.modificationTime, reverse=True):
        src = _read_table(f.path)
        prepared = _prepare_enrichment(src) if src is not None else None
        if prepared is None:
            print(f"Skipped (no usable key/value columns): {f.name}")
            continue
        kts_col, extra = prepared
        extra = extra.select([c for c in extra.columns if c not in df.columns])  # not joined twice
        df = df.join(F.broadcast(extra), F.upper(F.trim(df[kts_col])) == extra["join_key"], "left").drop("join_key")
        print(f"Joined {f.name} on {kts_col}")
    return df


def add_historical_region(df, regions):
    """regions: {TERYT voivodeship code: region}. The code is characters 5-6 of KTS_2_CODE (10011200000000 -> 12)."""
    region_map = F.create_map(*[F.lit(x) for pair in regions.items() for x in pair])
    return df.withColumn("historical_region", region_map[F.substring("KTS_2_CODE", 5, 2)])


# ---------------------------------------------------------------- Polish adjectives

def adjective_stem(adjective):
    """"Dolnośląskie" / "ząbkowicki" -> "dolnośląsk" / "ząbkowick"; None if it is not an adjective."""
    if not isinstance(adjective, str):  # missing value
        return None
    m = re.fullmatch(r"(.+k)(i|ie)", adjective.strip().lower())
    return m.group(1) if m else None  # cities with powiat status: the powiat is called e.g. "Olsztyn"


def adjective_ending(name, genitive=None):
    """-i (masculine), -a (feminine), -ie (neuter / plural), judged by the first word of the name.

    The official genitive (e.g. "-wa", "-wej Wsi") settles the unclear cases: Gać -> Gaci is feminine,
    Kalisz -> Kalisza masculine, Biały -> Białego masculine, Tychy -> Tychów plural.
    """
    first, *rest = re.split(r"[\s-]+", name)
    genitives = re.split(r"[\s-]+", genitive.strip().lstrip("-")) if isinstance(genitive, str) else []
    # Some entries give only the last word ("Nowy Świat": "-ta"); those say nothing about the first word
    first_genitive = genitives[0] if len(genitives) == 1 + len(rest) else ""
    if first.endswith("a"):
        return "a"
    if first[-1] in "oeę":
        return "ie"
    if first[-1] in "yi":
        if rest:  # "Nowy Świat" is masculine, "Kąty Wielkie" plural
            return "i" if rest[0][-1] not in "aeiouyęąó" else "ie"
        return "i" if first_genitive.endswith("ego") else "ie"
    if first_genitive:
        return "a" if first_genitive[-1] in "iy" else "i"
    return "a" if first in FEMININE or first.endswith(FEMININE_ENDINGS) else "i"


def with_adjective(name, adjective, genitive=None):
    """("Oleśnica", "Świętokrzyskie") -> "Oleśnica Świętokrzyska"."""
    stem = adjective_stem(adjective)
    if not stem or stem in name.lower():
        return None  # not an adjective, or the name already contains it
    return f"{name} {'-'.join(p.capitalize() for p in stem.split('-'))}{adjective_ending(name, genitive)}"


VOIVODESHIP_STEMS = {adjective_stem(v) for v in (
    "Dolnośląskie", "Kujawsko-pomorskie", "Lubelskie", "Lubuskie", "Łódzkie", "Małopolskie", "Mazowieckie", "Opolskie",
    "Podkarpackie", "Podlaskie", "Pomorskie", "Śląskie", "Świętokrzyskie", "Warmińsko-mazurskie", "Wielkopolskie",
    "Zachodniopomorskie",
)}


def _local_name(p, adjective):
    """Name with a powiat or gmina adjective, unless it reads like ANOTHER voivodeship (powiat opolski in Lubelskie)."""
    stem = adjective_stem(adjective)
    if stem in VOIVODESHIP_STEMS and stem != adjective_stem(p.voivodeship):
        return None
    return with_adjective(p.name, adjective, getattr(p, "genitive", None))


NAME_OPTIONS = {
    "voivodeship": lambda p: with_adjective(p.name, p.voivodeship, getattr(p, "genitive", None)),
    "powiat": lambda p: _local_name(p, p.powiat),
    # "Adamowo" in gmina Joniec -> "Adamowo Jonieckie"; no "Wierzbica Wierzbicka"
    "gmina": lambda p: _local_name(p, p.gmina_adjective) if p.gmina != p.name else None,
}


def _last_resort_name(p):
    """Two-part adjectives: powiat łódzki wschodni -> "Łódzka Wschodnia", powiat opolski in Lubelskie -> "Opolsko-Lubelska"."""
    genitive = getattr(p, "genitive", None)
    first, *rest = p.powiat.split()
    if rest:
        named = with_adjective(p.name, first, genitive)
        ending = {"i": "i", "a": "ia", "ie": "ie"}[adjective_ending(p.name, genitive)]
        return named and " ".join([named, *(w.capitalize()[:-1] + ending for w in rest)])
    stem = adjective_stem(first)
    return stem and with_adjective(p.name, f"{stem}o-{adjective_stem(p.voivodeship)}i", genitive)


def _is_repetitive(name, proposed):
    """True for "Wielkopole Wielkopolskie": the adjective starts like a word that is already in the name."""
    if not isinstance(proposed, str):
        return False
    starts = {word[:5] for word in re.split(r"[\s-]+", name.lower()) if len(word) >= 5}
    return any(word[:5] in starts for word in re.split(r"[\s-]+", proposed[len(name):].lower()))


# ---------------------------------------------------------------- proposing names

TYPE_ORDER = {"miasto": 0, "wieś": 1}  # every other type (osada, kolonia, ...) comes after the villages

def propose_names(places, taken, options):
    """places needs: name, place_type, gmina, powiat, voivodeship, population. Options are tried in the given order.

    Cities rank before villages and villages before settlements, then the bigger population wins; rank 1 keeps its name. Rows that already have a
    proposed_name are left as they are. An option is used only if no other place would get the same name (the one
    keeping its name counts too), nobody uses it already and it is not repetitive ("Lipno Lipnowskie"). Places left over after that (e.g. two villages with
    one name in the same gmina) take the most local name still free, the biggest place first.
    proposed_name stays empty if nothing is free.
    """
    out = places.copy()
    ranking = out.assign(type_order=out["place_type"].map(TYPE_ORDER).fillna(len(TYPE_ORDER))).sort_values(
        ["type_order", "population"], ascending=[True, False], na_position="last")
    out["population_rank"] = ranking.groupby("name").cumcount() + 1

    if "proposed_name" not in out:
        out["proposed_name"], out["name_basis"] = None, None
    keeps = out["proposed_name"].isna() & (out["population_rank"] == 1)
    out.loc[keeps, "proposed_name"] = out.loc[keeps, "name"]
    out.loc[keeps, "name_basis"] = "current name"

    taken = set(taken) | set(out["proposed_name"].dropna())
    for option in options:
        col = f"name_by_{option}"
        out[col] = [NAME_OPTIONS[option](p) for p in out.itertuples(index=False)]
        ok = out["proposed_name"].isna() & out[col].notna() & ~out[col].duplicated(keep=False) & ~out[col].isin(taken)
        ok &= ~pd.Series([_is_repetitive(*pair) for pair in zip(out["name"], out[col])], out.index)
        out.loc[ok, "proposed_name"] = out.loc[ok, col]
        out.loc[ok, "name_basis"] = option
        taken |= set(out.loc[ok, col])

    left = out[out["proposed_name"].isna()].sort_values("population_rank")
    for i, p in zip(left.index, left.itertuples(index=False)):
        candidates = [(getattr(p, f"name_by_{option}"), option) for option in reversed(options)]
        candidates.append((_last_resort_name(p), "powiat"))
        for candidate, basis in sorted(candidates, key=lambda c: _is_repetitive(p.name, c[0])):  # repetitive ones last
            if isinstance(candidate, str) and candidate not in taken:
                out.at[i, "proposed_name"], out.at[i, "name_basis"] = candidate, basis
                taken.add(candidate)
                break
    return out


def name_cities(cities, filled, population, year):
    """Propose names for cities. population: Series by BDL unit id, see load_gmina_population."""
    places = cities[["KTS_6_CODE", "KTS_6_NAME", "KTS_5_NAME", "KTS_2_NAME"]].set_axis(
        ["KTS_6_CODE", "name", "powiat", "voivodeship"], axis=1)
    places["gmina"] = places["name"]
    places["place_type"] = "miasto"
    places["teryt"] = _teryt(places["KTS_6_CODE"])
    # BDL unit id = KTS code without the leading "10"
    places["population"] = places["KTS_6_CODE"].str[2:].map(population).astype("Int64")
    places["population_year"] = year

    # The newest cities may have no figure for that year yet; name_villages fills it from the census.
    # That is fine as long as they do not compete with another city for the name.
    missing = places["population"].isna()
    if (missing & places["name"].duplicated(keep=False)).any():
        raise ValueError(f"Cities sharing a name without BDL population: {places.loc[missing, 'name'].tolist()}")
    if missing.any():
        print(f"No {year} population yet: {', '.join(places.loc[missing, 'name'])}")

    # Avoid every name already used on the gmina level, not only city names
    return propose_names(places, taken=filled["KTS_6_NAME"].dropna(), options=["voivodeship", "powiat"])


def name_villages(places, city_names, residents, simc, city_year):
    """Propose names for villages and settlements next to the cities, which keep their names from name_cities.

    A village keeps its name only if no city has it and it is the most populated village with that name.
    The others try voivodeship -> powiat -> gmina, always as an adjective ("Adamowo Jonieckie").
    Settlements (osada, kolonia, ...) are named last, so they never change the name of a city or a village.
    """
    places = places.sort_values("simc").copy()
    from_cities = places["teryt"].where(places["place_type"] == "miasto").map
    cities = city_names.set_index("teryt")

    # Cities: BDL population. Villages and the newest cities: residents in the census
    city_population = from_cities(cities["population"]).astype("Int64")
    places["population"] = city_population.fillna(places["simc"].map(residents).astype("Int64"))
    year = pd.Series(CENSUS_YEAR, index=places.index, dtype="Int64").where(city_population.isna(), city_year)
    places["population_year"] = year.where(places["population"].notna())
    places["proposed_name"] = from_cities(cities["proposed_name"]).astype("object")
    places["name_basis"] = from_cities(cities["name_basis"]).astype("object")

    # Also avoid the names of all other SIMC localities (e.g. parts of villages)
    main = places["place_type"].isin(TYPE_ORDER)
    named = propose_names(places[main], taken=simc["NAZWA"], options=list(NAME_OPTIONS))
    if main.all():
        return named
    everything = pd.concat([named, places[~main]]).loc[places.index]
    return propose_names(everything, taken=simc["NAZWA"], options=list(NAME_OPTIONS))


def check_names(place_names):
    """Raise an error if a proposed name is empty, repeated or contains brackets."""
    proposed = place_names["proposed_name"]
    if proposed.isna().any() or proposed.duplicated().any():
        raise ValueError("Some proposed names are empty or repeated; the tables were not updated.")
    if proposed.str.contains(r"[()]").any():
        raise ValueError("Some proposed names contain brackets; the tables were not updated.")


# ---------------------------------------------------------------- population, GUS BDL

def _bdl_get(session, url, params, max_failures=8):
    """GET with retries: waits when the request limit is used up (429) and when the GUS server has a hiccup (5xx)."""
    failures = 0
    while True:
        try:
            resp = session.get(url, params=params, timeout=60)
            if resp.status_code < 400:
                return resp.json()
            if resp.status_code != 429 and resp.status_code < 500:
                resp.raise_for_status()
            problem, failures = f"HTTP {resp.status_code}", failures + (resp.status_code != 429)
        except (requests.ConnectionError, requests.Timeout) as e:
            problem, failures = type(e).__name__, failures + 1
        if failures >= max_failures:
            raise RuntimeError(f"BDL keeps failing ({problem}) for {params}; run the cell again later to resume.")
        time.sleep(60 if problem == "HTTP 429" else 15 * failures)


def _bdl_pages(session, url, params, pause):
    """All results of a paged BDL request that have a value, as (unit id, value)."""
    rows, page, total = [], 0, None
    while total is None or page * 100 < total:
        data = _bdl_get(session, url, {**params, "format": "json", "page-size": 100, "page": page})
        total = data["totalRecords"]
        rows += [(r["id"], int(r["values"][0]["val"])) for r in data["results"] if r["values"]]
        page += 1
        time.sleep(pause)
    return rows


def load_gmina_population(volume_dir, year):
    """Population of every gmina and city by BDL unit id: about 40 requests the first time, then read from the volume."""
    path = f"{volume_dir}/bdl_gminas_{year}.csv"
    if not os.path.exists(path):
        with requests.Session() as session:
            rows = _bdl_pages(session, f"{BDL_API}/by-variable/{BDL_POPULATION}", {"unit-level": 6, "year": year}, 0.5)
        if not rows:
            raise ValueError(f"BDL has no population for {year} yet; use an earlier CITY_POPULATION_YEAR.")
        pd.DataFrame(rows, columns=["unit_id", "population"]).to_csv(path, index=False)
    return pd.read_csv(path, dtype={"unit_id": str}).drop_duplicates("unit_id").set_index("unit_id")["population"]


def load_residents(volume_dir, filled):
    """Residents of every locality in the 2021 census, by SIMC id.

    First run: about 435 requests, a bit over an hour, because BDL allows 100 anonymous requests per 15 minutes.
    Each finished voivodeship is saved to the volume, so an interrupted run resumes.
    """
    folder = f"{volume_dir}/bdl_residents_{CENSUS_YEAR}"
    os.makedirs(folder, exist_ok=True)
    voivodeships = filled[["KTS_2_CODE", "KTS_2_NAME"]].dropna().drop_duplicates()
    url = f"{BDL_API}/localities/by-variable/{BDL_RESIDENTS}"
    parts = []
    with requests.Session() as session:
        for code, name in voivodeships.itertuples(index=False):
            path = f"{folder}/{code[4:6]}.csv"
            if not os.path.exists(path):
                rows = _bdl_pages(session, url, {"unit-parent-id": code[2:], "year": CENSUS_YEAR}, SECONDS_PER_REQUEST)
                # Unit id = gmina code + "-" + SIMC id
                part = pd.DataFrame([(unit.split("-")[1], n) for unit, n in rows], columns=["simc", "residents"])
                part.to_csv(path, index=False)
                print(f"{time.strftime('%H:%M')} {name}: {len(part)} localities saved")
            parts.append(pd.read_csv(path, dtype={"simc": str}))
    return pd.concat(parts).drop_duplicates("simc").set_index("simc")["residents"]


def without_city_districts(residents, simc):
    """Residents without the districts of the five biggest cities (RM 95, 98), which are listed besides the cities."""
    return residents[~residents.index.isin(simc.loc[simc["RM"].isin(["95", "98"]), "SYM"])]


# ---------------------------------------------------------------- SIMC, the GUS register of localities

def _teryt(kts_codes):
    """TERYT code of a gmina inside its KTS code: characters 5-6 voivodeship, 10-14 powiat + gmina."""
    return kts_codes.str[4:6] + kts_codes.str[9:14]


def _download_simc(volume_dir):
    """The page has no direct link: the file comes back after submitting its form ("Pobierz" button)."""
    with requests.Session() as session:
        page = session.get(SIMC_PAGE, timeout=60)
        page.raise_for_status()
        fields = [dict(re.findall(r'(\w+)="([^"]*)"', tag)) for tag in re.findall(r"<input[^>]+>", page.text)]
        form = {f["name"]: html.unescape(f.get("value", ""))
                for f in fields if f.get("name") and f.get("type") in ("hidden", "text")}
        form |= {"__EVENTTARGET": "ctl00$body$BSIMCStatystycznyPobierz", "__EVENTARGUMENT": ""}
        resp = session.post(SIMC_PAGE, data=form, timeout=180)
        resp.raise_for_status()
    match = SIMC_FILE.search(resp.headers.get("content-disposition", ""))
    if not match or not resp.content.startswith(b"PK"):
        raise RuntimeError("eTERYT did not return the SIMC zip file; the download page may have changed.")
    with open(f"{volume_dir}/{match.group()}", "wb") as f:
        f.write(resp.content)
    return match.group()


def load_simc(volume_dir, refresh=False):
    """(register as a DataFrame, file name). Downloaded if it is not in the volume yet or if refresh is True."""
    saved = sorted(f.name for f in dbutils.fs.ls(volume_dir) if SIMC_FILE.fullmatch(f.name))
    file_name = saved[-1] if saved and not refresh else _download_simc(volume_dir)
    with zipfile.ZipFile(f"{volume_dir}/{file_name}") as z:
        csv_name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        simc = pd.read_csv(z.open(csv_name), sep=";", dtype=str, encoding="utf-8-sig").dropna(subset=["SYM"])
    return simc, file_name


def select_places(simc, filled, place_types):
    """Independent localities of the given types with their gmina, powiat and voivodeship names from KTS."""
    units = filled[filled["KTS_6_CODE"].notna()].drop_duplicates("KTS_6_CODE")
    units = units.assign(teryt=_teryt(units["KTS_6_CODE"]))[["teryt", "KTS_6_NAME", "KTS_5_NAME", "KTS_2_NAME"]]
    units = units.set_axis(["teryt", "gmina", "powiat", "voivodeship"], axis=1)

    places = simc[simc["RM"].isin(place_types) & (simc["SYM"] == simc["SYMPOD"])]
    places = places.assign(
        teryt=places["WOJ"] + places["POW"] + places["GMI"] + places["RODZ_GMI"],
        place_type=places["RM"].map(place_types),
    ).rename(columns={"NAZWA": "name", "SYM": "simc"}).merge(units, on="teryt", how="left", validate="many_to_one")
    if places["gmina"].isna().any():
        raise ValueError(f"No KTS unit for TERYT codes: {places.loc[places['gmina'].isna(), 'teryt'].unique()[:20]}")
    return places[["simc", "name", "place_type", "gmina", "powiat", "voivodeship", "teryt"]]


# ---------------------------------------------------------------- PRNG, the National Register of Geographical Names

def _to_degrees(dms):
    """Pairs like 52°54'36" 20°46'51" (latitude, longitude) -> two columns in decimal degrees."""
    parts = dms.str.extract(r"(\d+)°(\d+)'([\d.]+)\D+(\d+)°(\d+)'([\d.]+)").astype(float)
    return parts[0] + parts[1] / 60 + parts[2] / 3600, parts[3] + parts[4] / 60 + parts[5] / 3600


def load_prng(volume_dir):
    """Official genitive, adjective and coordinates (lat, lon) of every locality, by SIMC id.

    Downloaded once (about 25 MB, dane.gov.pl); delete the two PRNG files from the volume to get a newer edition.
    """
    zip_path, csv_path = f"{volume_dir}/PRNG_MIEJSCOWOSCI_XLSX.zip", f"{volume_dir}/PRNG_localities.csv"
    if not os.path.exists(csv_path):
        if not os.path.exists(zip_path):
            resp = requests.get(PRNG_URL, timeout=600)
            resp.raise_for_status()
            if not resp.content.startswith(b"PK"):
                raise RuntimeError("dane.gov.pl did not return the PRNG zip file.")
            with open(zip_path, "wb") as f:
                f.write(resp.content)
        temp_xlsx = f"{volume_dir}/PRNG_temp.xlsx"  # Spark reads the Excel file from the volume
        with zipfile.ZipFile(zip_path) as z, open(temp_xlsx, "wb") as f:
            f.write(z.read("PRNG_MIEJSCOWOSCI_XLSX.xlsx"))
        localities = (
            spark.read.format("excel").option("headerRows", 1).load(temp_xlsx)
            .select(F.col("identyfikator zewnętrzny").cast("string").alias("simc"),
                    F.col("dopełniacz").alias("genitive"), F.col("przymiotnik").alias("adjective"),
                    F.col("współrzędne geograficzne").alias("dms"))
            .dropna(subset=["simc"]).toPandas()
        )
        localities["lat"], localities["lon"] = _to_degrees(localities["dms"])
        localities.drop(columns="dms").to_csv(csv_path, index=False)
        os.remove(temp_xlsx)

    prng = pd.read_csv(csv_path, dtype={"simc": str, "genitive": str, "adjective": str})
    return prng.assign(simc=prng["simc"].str.zfill(7)).drop_duplicates("simc").set_index("simc")


def _gmina_adjectives(gminas, simc, prng):
    """{TERYT code: adjective of the place the gmina is named after, or None}."""
    seats = simc.assign(adjective=simc["SYM"].map(prng["adjective"]), gmina_id=simc["WOJ"] + simc["POW"] + simc["GMI"])
    seats = seats[seats["adjective"].notna()].sort_values("RM", ascending=False, kind="stable")  # cities (96) first
    in_gmina = {k: g for k, g in seats.groupby("gmina_id")[["NAZWA", "adjective"]]}
    cities = seats[seats["RM"] == "96"].drop_duplicates(["WOJ", "NAZWA"]).set_index(["WOJ", "NAZWA"])["adjective"].to_dict()
    anywhere = seats.groupby("NAZWA")["adjective"].agg(lambda a: a.value_counts().index[0]).to_dict()

    def find(teryt, gmina):
        seat = re.sub(r"\s*\(.*\)", "", gmina)  # "Dobra (Szczecińska)" -> "Dobra"
        local = in_gmina.get(teryt[:6])
        exact = local.loc[local["NAZWA"] == seat, "adjective"] if local is not None else []
        if len(exact):
            return exact.iloc[0]
        if (teryt[:2], seat) in cities:  # rural gmina around a city
            return cities[(teryt[:2], seat)]
        # "Lubicz" -> Lubicz Dolny, "Bystra-Sidzina" -> Bystra, "Słupia Konecka" -> Słupia
        for part in dict.fromkeys([seat, *seat.split("-"), seat.split()[0]]):
            if local is not None:
                similar = local.loc[(local["NAZWA"] == part) | local["NAZWA"].str.startswith(part + " "), "adjective"]
                if len(similar):
                    return similar.iloc[0]
        return anywhere.get(seat)

    return {teryt: find(teryt, gmina) for teryt, gmina in gminas.itertuples(index=False)}


def add_official_forms(places, simc, prng):
    """Add gmina_adjective ("Joniec" -> "joniecki") and genitive ("Adamowo" -> "-wa")."""
    adjectives = _gmina_adjectives(places[["teryt", "gmina"]].drop_duplicates("teryt"), simc, prng)
    return places.assign(gmina_adjective=places["teryt"].map(adjectives), genitive=places["simc"].map(prng["genitive"]))


# ---------------------------------------------------------------- post codes

def _download_in_pieces(url, path, piece=64 * 1024 * 1024):
    """Download a large file, three pieces at a time; a failed piece is tried again."""
    head = requests.head(url, timeout=60, allow_redirects=True)
    head.raise_for_status()
    url, size = head.url, int(head.headers["content-length"])  # "latest" may redirect: all pieces from one edition
    with open(path, "wb") as f:
        f.truncate(size)

    def fetch(start):
        end = min(start + piece, size) - 1
        for attempt in range(5):
            try:
                resp = requests.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
                if resp.status_code == 206 and len(resp.content) == end - start + 1:
                    with open(path, "r+b") as f:
                        f.seek(start)
                        f.write(resp.content)
                    return
            except requests.RequestException:
                pass
            time.sleep(3 * (attempt + 1))
        raise RuntimeError(f"Could not download bytes {start}-{end} of {url}.")

    with ThreadPoolExecutor(3) as pool:
        list(pool.map(fetch, range(0, size, piece)))


def _extract_osm_addresses(codes_csv, offices_csv):
    """Count the addresses of every place and post code in OpenStreetMap, and list the Poczta Polska offices."""
    import osmium  # needed only here, so the other notebooks do not have to install it

    counts, offices = Counter(), []
    with tempfile.TemporaryDirectory() as folder:
        extract = f"{folder}/poland.osm.pbf"
        _download_in_pieces(OSM_EXTRACT, extract)
        for item in osmium.FileProcessor(extract).with_filter(osmium.filter.KeyFilter("addr:postcode")):
            tags = item.tags
            code = tags["addr:postcode"].strip()
            if not POST_CODE.fullmatch(code):
                continue
            if "addr:city:simc" in tags:
                counts[tags["addr:city:simc"].strip().zfill(7), code] += 1
            if tags.get("amenity") == "post_office":
                label = " ".join(tags.get(key, "") for key in ("name", "operator", "brand")).lower()
                town = tags.get("addr:city") or tags.get("addr:place")
                if town and "poczt" in label and not OTHER_CARRIERS.search(label):
                    offices.append((code, town))
    pd.DataFrame([(*key, n) for key, n in counts.items()], columns=["simc", "post_code", "addresses"]).to_csv(codes_csv, index=False)
    pd.DataFrame(offices, columns=["post_code", "town"]).to_csv(offices_csv, index=False)


def load_post_data(volume_dir):
    """Three tables for add_post_codes: addresses per SIMC id and post code, post offices, and GeoNames post codes.

    The first run reads the OpenStreetMap extract of Poland (2 GB, about 4 minutes) and keeps only two small files in
    the volume. Delete osm_post_codes.csv, osm_post_offices.csv and GeoNames_PL.zip there to get newer data.
    """
    codes_csv, offices_csv = f"{volume_dir}/osm_post_codes.csv", f"{volume_dir}/osm_post_offices.csv"
    if not (os.path.exists(codes_csv) and os.path.exists(offices_csv)):
        _extract_osm_addresses(codes_csv, offices_csv)
    geonames_zip = f"{volume_dir}/GeoNames_PL.zip"
    if not os.path.exists(geonames_zip):
        resp = requests.get(GEONAMES_ZIP, timeout=120)
        resp.raise_for_status()
        with open(geonames_zip, "wb") as f:
            f.write(resp.content)
    with zipfile.ZipFile(geonames_zip) as z, z.open("PL.txt") as f:  # columns: code, place, TERYT gmina code
        geonames = pd.read_csv(f, sep="\t", header=None, dtype=str, usecols=[1, 2, 8])
    geonames.columns = ["post_code", "name", "gmina_id"]
    return pd.read_csv(codes_csv, dtype={"simc": str}), pd.read_csv(offices_csv), geonames


def _km_to_code(rows, centres, prng):
    """Distance from each place to the centre of its post code area (flat approximation, fine within Poland)."""
    at = prng[["lat", "lon"]].reindex(rows["simc"]).set_index(rows.index)
    centre = centres.reindex(rows["post_code"]).set_index(rows.index)
    return (((at["lat"] - centre["lat"]) * 111.2) ** 2 + ((at["lon"] - centre["lon"]) * 68.5) ** 2) ** 0.5


def add_post_codes(place_names, post_codes, post_offices, geonames, prng):
    """Add post_code, post_code_count, post_code_source, post_office and post_office_basis.

    A place gets the code that most of its addresses have in OpenStreetMap. GeoNames, matched by name and gmina, fills
    in the places without such addresses, or with only one or two that it contradicts. Codes used far away from the
    place (MAX_CODE_KM) are typing errors and are ignored in both sources.
    No open register names the post office of a code, so the town is worked out: a city that uses the code, or else
    the town of a mapped post office, the gmina seat, the place with most addresses.
    """
    columns = ["simc", "name", "place_type", "gmina"]
    used = post_codes.merge(place_names[columns], on="simc")
    located = used.join(prng[["lat", "lon"]], on="simc").dropna(subset=["lat"])
    by_address = located.loc[located.index.repeat(located["addresses"].clip(upper=200))]
    centres = by_address.groupby("post_code")[["lat", "lon"]].median()  # a mistyped code does not move the median
    used = used[~(_km_to_code(used, centres, prng) > MAX_CODE_KM)]
    used = used.sort_values(["addresses", "post_code"], ascending=[False, True])

    keys = place_names[columns].assign(gmina_id=place_names["teryt"].str[:6])
    backup = geonames.drop_duplicates().merge(keys, on=["name", "gmina_id"])
    backup["km"] = _km_to_code(backup, centres, prng)
    backup = backup[~(backup["km"] > MAX_CODE_KM)].sort_values(["km", "post_code"])

    simc = place_names["simc"]
    main = used.drop_duplicates("simc").set_index("simc")
    code = simc.map(main["post_code"])
    other = simc.map(backup.drop_duplicates("simc").set_index("simc")["post_code"])
    known = set(zip(backup["simc"], backup["post_code"]))
    contradicted = other.notna() & pd.Series([pair not in known for pair in zip(simc, code)], simc.index)
    in_osm = code.notna() & ~(contradicted & (simc.map(main["addresses"]) <= 2))
    code = code.where(in_osm, other)
    source = pd.Series("OpenStreetMap", simc.index).where(in_osm, "GeoNames").where(code.notna())

    count = simc.map(used[used["addresses"] >= 3].groupby("simc").size()).fillna(1)  # 1-2 addresses are often typos
    other_count = simc.map(backup.groupby("simc").size())
    # Many addresses in big cities have no SIMC id in OpenStreetMap, so a city gets the higher of the two counts
    low = ~in_osm | ((place_names["place_type"] == "miasto") & (other_count > count))
    count = count.mask(low, other_count)

    only_geonames = place_names.loc[~in_osm & code.notna(), columns].assign(post_code=code, addresses=1)
    used = pd.concat([used, only_geonames])
    common = used[used["addresses"] / used.groupby("post_code")["addresses"].transform("sum") >= 0.05]
    seat = common["gmina"].str.replace(r"\s*\(.*\)", "", regex=True)
    mapped = post_offices[post_offices["town"].isin(place_names["name"])].rename(columns={"town": "name"})
    mapped = mapped.value_counts(["post_code", "name"]).reset_index()
    towns = {}
    for basis, rows in [  # a later step replaces the earlier ones
        ("most addresses", used), ("gmina seat", common[common["name"] == seat]),
        ("mapped post office", mapped), ("city", common[common["place_type"] == "miasto"]),
    ]:
        towns.update({c: (name, basis) for c, name in rows.drop_duplicates("post_code")[["post_code", "name"]].itertuples(index=False)})
    office = code.map(towns)
    return place_names.assign(
        post_code=code, post_code_count=count.where(code.notna()).astype("Int64"), post_code_source=source,
        post_office=office.str[0], post_office_basis=office.str[1],
    )


# ---------------------------------------------------------------- saving

def save_table(df, full_name, comment, column_comments):
    """Overwrite a Unity Catalog table, set its comments and return the number of rows."""
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(full_name)
    spark.sql(f"COMMENT ON TABLE {full_name} IS '{comment}'")
    for column in set(column_comments) & set(df.columns):
        spark.sql(f"ALTER TABLE {full_name} ALTER COLUMN {column} COMMENT '{column_comments[column]}'")
    return spark.table(full_name).count()


# ---------------------------------------------------------------- map

class PlaceLayer(MacroElement):
    """Points with a text label fixed right next to each of them.

    places: dicts with lat, lon, label, details (HTML), color and radius, most important first. The details appear
    while the mouse is over a point; a click pins them.
    Labels are anchored to the coordinates of their point, so they stay beside it at every zoom level. As many as fit
    without overlapping are shown, each on the first free side of its point; zooming in reveals the others.
    The map is zoomed to bounds again when it changes size, until the user moves it: a map drawn while its cell is
    off-screen has no size yet.
    """

    _template = Template("""
        {% macro script(this, kwargs) %}
        (function () {
            var map = {{ this._parent.get_name() }}, box = map.getContainer();
            var labels = {{ this.places | tojson }}.map(function (p) {
                var at = [p.lat, p.lon], gap = p.radius + 3;
                var point = L.circleMarker(at, {
                    radius: p.radius, color: "#fff", weight: 1.5, fillColor: p.color, fillOpacity: 0.95
                });
                point.on("mouseover", function () {  // open towards the middle of the map, so nothing is cut off
                    var c = map.latLngToContainerPoint(at), size = map.getSize(), r = p.radius;
                    var side = c.x < 150 ? "right" : c.x > size.x - 150 ? "left" : c.y < 200 ? "bottom" : "top";
                    var tip = point.getTooltip().options;
                    tip.direction = side;
                    tip.offset = L.point({right: [r, 0], left: [-r, 0], bottom: [0, r], top: [0, -r]}[side]);
                });
                point.bindTooltip(p.details, {opacity: 1}).bindPopup(p.details, {maxWidth: 360});
                point.on("popupopen", function () { point.closeTooltip(); });
                point.on("tooltipopen", function () { if (point.isPopupOpen()) { point.closeTooltip(); } });
                point.addTo(map);
                var label = L.marker(at, {interactive: false, keyboard: false, icon: L.divIcon({
                    className: "", iconSize: [0, 0],
                    html: '<div style="position:absolute;left:0;top:0;white-space:nowrap;font:11px/15px sans-serif;' +
                        'color:#222;background:rgba(255,255,255,.92);padding:0 3px;border-radius:3px;' +
                        'box-shadow:0 1px 2px rgba(0,0,0,.4)">' + p.label + '</div>'
                })}).addTo(map);
                return {point: point, el: label.getElement().firstChild, sides: [
                    "translate(" + gap + "px, -50%)",
                    "translate(calc(-100% - " + gap + "px), -50%)",
                    "translate(-50%, calc(-100% - " + gap + "px))",
                    "translate(-50%, " + gap + "px)"
                ]};
            });

            function overlaps(a, b) {
                return a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top;
            }
            function update() {
                var frame = box.getBoundingClientRect(), taken = [];
                var points = labels.map(function (l) {
                    var c = map.latLngToContainerPoint(l.point.getLatLng()), r = l.point.getRadius();
                    var x = frame.left + c.x, y = frame.top + c.y;
                    return {left: x - r, right: x + r, top: y - r, bottom: y + r};
                });
                labels.forEach(function (l) {
                    // First choice: a side that covers no other point; second: one that only avoids other labels
                    var found = [points, []].some(function (avoid) {
                        return l.sides.some(function (side) {
                            l.el.style.transform = side;
                            var r = l.el.getBoundingClientRect();
                            var ok = r.left >= frame.left && r.right <= frame.right && r.top >= frame.top &&
                                r.bottom <= frame.bottom && !taken.concat(avoid).some(function (o) { return overlaps(r, o); });
                            if (ok) { taken.push(r); }
                            return ok;
                        });
                    });
                    if (!found) { l.el.style.transform = l.sides[0]; }
                    l.el.style.visibility = found ? "visible" : "hidden";
                });
            }
            map.on("zoomend moveend", function () { setTimeout(update, 60); });

            var bounds = {{ this.bounds | tojson }}, touched = false;
            ["pointerdown", "wheel", "keydown"].forEach(function (e) {
                box.addEventListener(e, function () { touched = true; }, {capture: true, passive: true});
            });
            new ResizeObserver(function () {
                if (!box.clientWidth || !box.clientHeight) { return; }
                map.invalidateSize({animate: false});
                if (!touched) { map.fitBounds(bounds, {maxZoom: 12, animate: false}); }
                setTimeout(update, 400);
            }).observe(box);
        })();
        {% endmacro %}
    """)

    def __init__(self, places):
        super().__init__()
        self._name = "PlaceLayer"
        self.places = places
        lats, lons = [p["lat"] for p in places], [p["lon"] for p in places]
        self.bounds = [[min(lats), min(lons)], [max(lats), max(lons)]]


def _find_places(name, place_names):
    """Rows called name; upper and lower case do not matter if there is no exact match."""
    found = place_names[place_names["name"] == name]
    if found.empty:
        found = place_names[place_names["name"].str.casefold() == name.strip().casefold()]
    if found.empty:
        close = difflib.get_close_matches(name.strip().title(), place_names["name"].unique(), 3, 0.7)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        raise ValueError(f"No city or village is called '{name}'.{hint}")
    return found


def _name_legend(name, points):
    counts = points["name_basis"].value_counts()
    rows = "".join(
        f'<div style="margin-top:4px"><span style="display:inline-block;width:10px;height:10px;border-radius:50%;'
        f'background:{color};margin-right:6px"></span>{"keeps its name" if basis == "current name" else "named after the " + basis}'
        f" ({counts[basis]})</div>"
        for basis, color in BASIS_COLORS.items() if basis in counts
    )
    note = '<div style="margin-top:6px;color:#555">Zoom in to see all labels. Point at a place for details, click to pin them.</div>'
    title = f"<b>{html.escape(name)}</b>: {len(points)} {'place' if len(points) == 1 else 'places'}"
    return Legend(f'<details open><summary style="cursor:pointer">{title}</summary>{rows}{note}</details>', 250, 1.4)


def _post_code_text(p):
    code, count = getattr(p, "post_code", None), getattr(p, "post_code_count", None)
    if pd.isna(code):
        return "not known"
    return f"{code} (+{int(count) - 1:,} more)" if count > 1 else code


def _details_card(p, color):
    """Bold key: regular value pairs describing one place, with the colour of its point on the left."""
    population = "no own census figure" if pd.isna(p.population) else f"{int(p.population):,} ({int(p.population_year)})"
    facts = {
        "Proposed Name": p.proposed_name, "Current Name": p.name, "SIMC": p.simc,
        "Post Code": _post_code_text(p), "Voivodeship": p.voivodeship,
        "Powiat": p.powiat, "Gmina": p.gmina, "Population": population,
    }
    rows = "".join(
        f'<tr><td style="font-weight:bold;padding:1px 12px 1px 0;white-space:nowrap">{key}:</td>'
        f'<td style="font-weight:normal;padding:1px 0">{html.escape(str(value))}</td></tr>'
        for key, value in facts.items()
    )
    return (
        f'<div style="border-left:4px solid {color};padding:2px 4px 2px 10px">'
        f'<table style="border-collapse:collapse;font:12px/1.5 sans-serif;color:#222">{rows}</table></div>'
    )


def render_name_map(name, place_names, prng=None, height=850):
    """Show every city and village called name on OpenStreetMap, labelled with its proposed name.

    name: e.g. "Nowa Wieś". place_names: result of name_villages with prng, the result of load_prng, or the saved
    places table, which already has the coordinates. height: in pixels.
    """
    points = _find_places(name, place_names).sort_values("population_rank")
    if prng is not None:
        points = points.join(prng[["lat", "lon"]], on="simc")
    without = points["lat"].isna()
    if without.any():
        print(f"No coordinates for: {', '.join(points.loc[without, 'proposed_name'])}")
    points = points[~without]
    if points.empty:
        return

    m = folium.Map(tiles="OpenStreetMap", zoom_snap=0.25)
    for area in load_areas(tuple(sorted(place_names["teryt"].str[:2].unique()))):
        folium.GeoJson(json.loads(area["geojson"]), style_function=lambda _: BORDER_STYLE, interactive=False).add_to(m)

    markers = []
    for p in points.itertuples():
        color = BASIS_COLORS[p.name_basis]
        markers.append({
            "lat": p.lat, "lon": p.lon, "label": html.escape(p.proposed_name), "details": _details_card(p, color),
            "color": color, "radius": 7 if p.population_rank == 1 else 5,
        })
    PlaceLayer(markers).add_to(m)
    _name_legend(points["name"].iloc[0], points).add_to(m)
    folium.Figure(width="100%", height=height).add_child(m)
    displayHTML(m.get_root()._repr_html_())
