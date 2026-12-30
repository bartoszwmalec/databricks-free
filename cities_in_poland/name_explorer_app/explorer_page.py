"""Page with a searchable list of repeated place names and a map of the chosen one.

Used by the Name_Explorer notebook and by the Databricks App (app.py):

    rows = spark.sql(QUERY.format(table="workspace.cities_in_poland.places")).collect()
    displayHTML(build_page(rows, start="Zawada", height="800px"))
"""
import json
from itertools import groupby
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASES = ["current name", "voivodeship", "powiat", "gmina"]  # same order as BASES in explorer.html

# Every place whose name occurs more than once, the one that keeps its name first
QUERY = """
    SELECT name, proposed_name, name_basis, voivodeship, powiat, gmina, population, population_year, lat, lon,
           simc, post_code, post_code_count
    FROM {table}
    QUALIFY count(*) OVER (PARTITION BY name) > 1
    ORDER BY name, population_rank
"""


def build_page(rows, start="", height="100vh"):
    """HTML page with all the data inside, so choosing a name needs no server.

    rows: result of QUERY. start: name shown first. height: CSS height of the page.
    """
    names = [
        [name, [[proposed, BASES.index(basis), *details] for _, proposed, basis, *details in places]]
        for name, places in groupby(rows, key=lambda row: row[0])
    ]
    borders = json.loads((HERE / "voivodeships.geojson").read_text(encoding="utf-8"))
    data = json.dumps({"start": start, "borders": borders, "names": names}, ensure_ascii=False, separators=(",", ":"))
    page = (HERE / "explorer.html").read_text(encoding="utf-8")
    return page.replace("__HEIGHT__", height).replace("__DATA__", data.replace("</", "<\\/"))
