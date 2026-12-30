"""Page with a grouped, searchable list of place names and a map of the chosen one.

Used by the Name_Explorer notebook and by the Databricks App (app.py):

    rows = spark.sql(QUERY.format(table="workspace.cities_in_poland.places")).collect()
    displayHTML(build_page(rows, start="Zawada", height="800px"))
"""
import json
from itertools import groupby
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASES = ["current name", "voivodeship", "powiat", "gmina"]  # same order as BASES in explorer.html

# Every place; within a name, the one that keeps it comes first
QUERY = """
    SELECT name, proposed_name, name_basis, voivodeship, powiat, gmina, population, population_year, lat, lon,
           simc, post_code, post_code_count
    FROM {table}
    ORDER BY name, population_rank
"""


def compact(rows):
    """(gminas, names) as described in explorer.html: repeated texts are stored once to keep the page small."""
    gminas, names = {}, []
    for name, places in groupby(rows, key=lambda row: row[0]):
        short = []
        for _, proposed, basis, voivodeship, powiat, gmina, population, year, lat, lon, *codes in places:
            unit = gminas.setdefault((gmina, powiat, voivodeship), len(gminas))
            at = [None, None] if lat is None else [round(lat, 5), round(lon, 5)]
            short.append([0 if proposed == name else proposed, BASES.index(basis), unit, population, year, *at, *codes])
        names.append([name, short])
    return list(gminas), names


def build_page(rows, start="", height="100vh"):
    """HTML page with all the data inside, so choosing a name needs no server.

    rows: result of QUERY. start: name shown first. height: CSS height of the page.
    """
    gminas, names = compact(rows)
    borders = json.loads((HERE / "voivodeships.geojson").read_text(encoding="utf-8"))
    data = {"start": start, "borders": borders, "gminas": gminas, "names": names}
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    page = (HERE / "explorer.html").read_text(encoding="utf-8")
    return page.replace("__HEIGHT__", height).replace("__DATA__", text)
