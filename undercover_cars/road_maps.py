"""Interactive road maps for the unmarked police car notebook.

    from road_maps import render_patrol_map, render_roads_map

    render_roads_map([{"A4": ["Województwo Dolnośląskie", "Powiat wrocławski"]}])   # chosen roads
    render_patrol_map(df, row_index=0)                                              # area and roads of one post

Both functions display the map and return the folium.Map. Roads, districts and borders come from the Unity Catalog
tables in UC_SCHEMA. District names, outlines and neighbours are read once per session, because they do not change;
roads are read on every call, so new rows in fact_road_gmina show up straight away.
"""
import difflib
import html
import json
import re
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, reduce
from operator import or_

import folium
from branca.element import MacroElement
from databricks.sdk.runtime import displayHTML, spark
from jinja2 import Template
from pyspark.sql import functions as F

UC_SCHEMA = "workspace.undercover_cars"
LEVELS = {"wojewodztwo": "voivodeship", "powiat": "powiat", "gmina": "gmina"}
CODE_COLUMN = {2: "woj_code", 4: "pow_code", 7: "gmina_code"}  # TERYT code length -> column
WOJ = r"woj(?:ewodztwo|\.)?\s*"
GEOJSON = "st_asgeojson(st_geomfromwkb(geom_wkb)) AS geojson"

ROAD_COLORS = ["#1a73e8", "#d93025", "#188038", "#f29900", "#9334e6", "#00897b"]
PATROL_COLORS = ROAD_COLORS + [
    "#c2185b", "#795548", "#3949ab", "#00acc1", "#827717",
    "#ff7043", "#5f6368", "#7cb342", "#ad1457", "#000000",
]
AREA_STYLE = {"color": "#444", "weight": 2, "dashArray": "6 4", "fillColor": "#1a73e8", "fillOpacity": 0.25}
TRIPS_STYLE = {"color": "#666", "weight": 1, "dashArray": "3 5", "fillColor": "#1a73e8", "fillOpacity": 0.08}


# ---------------------------------------------------------------- district names

def _norm(text):
    """Lowercase and strip Polish diacritics: 'Dolnośląskie' -> 'dolnoslaskie'."""
    text = unicodedata.normalize("NFKD", text.strip().lower().replace("ł", "l"))
    return re.sub(r"\s+", " ", "".join(c for c in text if not unicodedata.combining(c)))


def _split_level(text):
    """'Powiat Wrocław' -> ('powiat', 'wroclaw'); 'Wrocław' -> (None, 'wroclaw')."""
    first, _, rest = _norm(text).partition(" ")
    return (LEVELS[first], rest) if first in LEVELS and rest else (None, _norm(text))


def resolve_district(district, lookup):
    """Return the TERYT codes for a district name or code."""
    if re.fullmatch(r"\d{2}|\d{4}|\d{7}", district.strip()):
        return [district.strip()]
    level, name = _split_level(district)
    for lvl in [level] if level else ["voivodeship", "powiat", "gmina"]:
        codes = lookup.get((lvl, name))
        if codes:
            if len(codes) > 1:
                print(f"WARNING: '{district}' matches {codes}; drawing all. Pass a TERYT code to pick one.")
            return codes
    raise ValueError(f"Unknown district '{district}'. Check dim_district.label or pass a TERYT code.")


def find_district(name, woj, city, lookup):
    """TERYT code of a town or powiat, looked up inside voivodeship `woj` when it is known."""
    def options(level, is_city):
        return {
            key: [c for c in codes if c.startswith(woj or "") and (level == "gmina" or (c[2:] > "60") == is_city)]
            for (lvl, key), codes in lookup.items() if lvl == level
        }
    if city:
        codes = options("powiat", True).get(name) or [
            c for c in options("gmina", True).get(name, []) if c[-1] in "13"  # urban or urban-rural, not rural
        ]
    else:
        name = {"bielsko-biala": "bielski"}.get(name, name)
        powiats = {k: c for k, c in options("powiat", False).items() if c}
        # Exact name, then a shortened one ("lodzki" -> "lodzki wschodni"), then a typo.
        close = [k for k in powiats if k.startswith(name[:-1])] or difflib.get_close_matches(name, powiats, 1, 0.85)
        codes = powiats.get(name) or (powiats[close[0]] if len(close) == 1 else [])
    return codes[0] if len(codes) == 1 else None


# ---------------------------------------------------------------- reading a post

def patrol_text(items):
    """Return the patrolled-area text of a post, or None if it has none."""
    items = [_norm(i) for i in items or []]
    label = re.compile(r"(?:nadzorowan|obslugiwan)\w*\s+teren\w*\s*:?\s*")
    start = next((i for i, t in enumerate(items) if label.search(t)), None)
    if start is None:  # a few posts leave the label out
        start = next((i for i, t in enumerate(items) if re.match(r"miasto .*(\d|powiat)", t)), None)
    if start is None:
        return None
    text = label.split(items[start], maxsplit=1)[-1]
    for following in items[start + 1:]:  # long lists continue on the next lines
        if not (text.endswith(":") or re.match(WOJ + r"[a-z-]+\s*[,:]\s*powiaty", following)):
            break
        text += " " + following
    return text


def parse_roads(text):
    """'autostrada a4, drogi krajowe numer: 3 i 94' -> ['A4', 'DK3', 'DK94'], in text order."""
    found = [(m.start(), f"A{m[1]}") for m in re.finditer(r"autostrad[a-z]*\s+(\d+)", text)]
    found += [(m.start(), m[1].upper() + m[2]) for m in re.finditer(r"(?:\b|(?<=autostrada))([as])(\d{1,2})\b", text)]
    numbered = r"drog[a-z]*\s+(krajow|wojewodzk)[a-z]*\D{0,12}?(\d+(?:\s*(?:,|\bi\b|\boraz\b)\s*\d+)*)"
    for m in re.finditer(numbered, text):
        prefix = "DK" if m[1] == "krajow" else "DW"
        found += [(m.start(2) + n.start(), prefix + n[0]) for n in re.finditer(r"\d+", m[2])]
    return list(dict.fromkeys(road for _, road in sorted(found)))


def parse_patrol(items, lookup):
    """Extract roads and district codes from a post's text items."""
    text = patrol_text(items)
    if text is None:
        return None
    text, *extra = re.split(r"\+\s*wycieczki", text, maxsplit=1)
    voivodeships = {key: codes[0] for (lvl, key), codes in lookup.items() if lvl == "voivodeship"}
    mentioned = re.findall(WOJ + r"([a-z-]+)", _norm(" ".join(items)))
    home = next((voivodeships[w] for w in mentioned if w in voivodeships), None)

    codes, unknown = [], []

    def add(name, code):
        codes.append(code) if code else unknown.append(name)

    for w in re.findall(r"cale\s+" + WOJ + r"([a-z-]+)", text):
        add(w, voivodeships.get(w))
    listed = WOJ + r"([a-z-]+)\s*[,:]\s*powiaty:?\s*(.+?)(?=" + WOJ + r"[a-z-]+\s*[,:]\s*powiaty|cale\s+woj|$)"
    for w, names in re.findall(listed, text):
        for name in re.split(r",|\bi\b|\boraz\b", names):
            city = re.match(r"\s*m\.\s*", name)
            name = (name[city.end():] if city else name).split(". ")[0].strip(" .")
            if name:
                add(name, find_district(name, voivodeships.get(w), bool(city), lookup))
    for name in re.findall(r"miasto\s+(?:stoleczne\s+)?([a-z -]+?)(?=\s+(?:i|oraz)\s+powiat|\s*[.,]|\s*$)", text):
        add(name, find_district(name, home, True, lookup))
    for name in re.findall(r"powiat\s+([a-z-]+)", text):
        add(name, find_district(name, home, False, lookup))

    whole_woj = not codes and home is not None
    return {
        "text": text.strip(), "roads": parse_roads(text), "codes": list(dict.fromkeys(codes)) or [home] * whole_woj,
        "unknown": unknown, "whole_woj": whole_woj, "trips": bool(extra),
    }


# ---------------------------------------------------------------- loading from Unity Catalog

@lru_cache(maxsize=None)
def load_district_lookup():
    """{(level, normalised name): [TERYT codes]}."""
    lookup = {}
    for r in spark.table(f"{UC_SCHEMA}.dim_district").select("level", "code", "name").collect():
        lookup.setdefault((r["level"], _split_level(r["name"])[1]), []).append(r["code"])
    return lookup


@lru_cache(maxsize=None)
def load_category_names():
    """{'DK': 'National road', ...}."""
    return {r["category"]: r["name_en"] for r in spark.table(f"{UC_SCHEMA}.ref_road_category").collect()}


@lru_cache(maxsize=256)
def load_areas(codes):
    """Outline and bounding box of each district in codes (a tuple of TERYT codes)."""
    return (
        spark.table(f"{UC_SCHEMA}.dim_district").filter(F.col("code").isin(list(codes)))
        .select("code", "label", "min_lat", "min_lon", "max_lat", "max_lon", F.expr(GEOJSON)).collect()
    )


@lru_cache(maxsize=256)
def load_neighbours(powiats):
    """Powiats sharing a border with the given ones (a tuple of TERYT codes), without the given ones."""
    if not powiats:
        return []
    codes = ", ".join(f"'{c}'" for c in powiats)
    # Borders are compared at full resolution: simplified outlines can leave gaps between neighbours.
    return spark.sql(f"""
        WITH powiat AS (
            SELECT d.code, d.label, d.min_lat, d.min_lon, d.max_lat, d.max_lon, d.geom_wkb AS outline, o.geom_wkb AS border
            FROM {UC_SCHEMA}.dim_district d JOIN {UC_SCHEMA}.osm_admin_area o ON d.osm_rel_id = o.osm_rel_id
            WHERE d.level = 'powiat'
        )
        SELECT code, label, min_lat, min_lon, max_lat, max_lon, st_asgeojson(st_geomfromwkb(outline)) AS geojson
        FROM powiat n LEFT SEMI JOIN (SELECT * FROM powiat WHERE code IN ({codes})) h
          ON n.min_lon <= h.max_lon + 0.01 AND h.min_lon <= n.max_lon + 0.01
         AND n.min_lat <= h.max_lat + 0.01 AND h.min_lat <= n.max_lat + 0.01
         AND st_intersects(st_geomfromwkb(n.border), st_geomfromwkb(h.border))
        WHERE code NOT IN ({codes})
        ORDER BY label
    """).collect()


def load_roads(road_codes):
    """Rows of fact_road_gmina for {road: TERYT codes to clip to, or an empty tuple for the whole road}."""
    if not road_codes:
        return []
    roads_by_area = {}
    for road, codes in road_codes.items():
        roads_by_area.setdefault(tuple(codes), []).append(road)

    predicates = []
    for codes, roads in roads_by_area.items():  # road_key and woj_code are the table's clustering keys
        predicate = F.col("road_key").isin(roads)
        if codes:
            by_length = {n: [c for c in codes if len(c) == n] for n in CODE_COLUMN}
            predicate &= reduce(or_, [F.col(CODE_COLUMN[n]).isin(some) for n, some in by_length.items() if some])
        predicates.append(predicate)
    return (
        spark.table(f"{UC_SCHEMA}.fact_road_gmina").filter(reduce(or_, predicates))
        .select("road_key", "category", "min_lat", "min_lon", "max_lat", "max_lon", F.expr(GEOJSON)).collect()
    )


@lru_cache(maxsize=1)
def load_posts(df):
    """Posts of df, newest first. Collected once per df, because every read of df repeats its ai_query calls."""
    # Sorted, because df has no fixed row order and an index could point to another post next time.
    return (
        df.select("Post ID", "Published", "URL", "plate", "Post text")
        .orderBy(F.col("Published").desc(), "Post ID", "plate").collect()
    )


def _together(*loaders):
    """Run the loaders at the same time: each one waits for its own query."""
    with ThreadPoolExecutor(len(loaders)) as pool:
        return [f.result() for f in [pool.submit(loader) for loader in loaders]]


# ---------------------------------------------------------------- drawing

class Legend(MacroElement):
    """Map control in the bottom left corner showing an HTML block."""

    _template = Template("""
        {% macro script(this, kwargs) %}
        var {{ this.get_name() }} = L.control({position: "bottomleft"});
        {{ this.get_name() }}.onAdd = function () {
            var div = L.DomUtil.create("div");
            div.innerHTML = {{ this.content | tojson }};
            L.DomEvent.disableClickPropagation(div);
            return div;
        };
        {{ this.get_name() }}.addTo({{ this._parent.get_name() }});
        {% endmacro %}
    """)

    def __init__(self, body, max_width, line_height):
        super().__init__()
        self._name = "Legend"
        self.content = (
            f'<div style="background:#fff;color:#222;padding:8px 10px;border-radius:4px;max-width:{max_width}px;'
            f'box-shadow:0 1px 4px rgba(0,0,0,.4);font:12px/{line_height} sans-serif">{body}</div>'
        )


def _group_by_road(rows):
    """{road: [GeoJSON geometries]}."""
    pieces = {}
    for r in rows:
        pieces.setdefault(r["road_key"], []).append(json.loads(r["geojson"]))
    return pieces


def _category_names(rows):
    """{road: category name in English}."""
    names = load_category_names()
    return {r["road_key"]: names.get(r["category"]) or r["category"] for r in rows}


def _bounds(rows):
    """[[south, west], [north, east]] around all rows."""
    return [
        [min(r["min_lat"] for r in rows), min(r["min_lon"] for r in rows)],
        [max(r["max_lat"] for r in rows), max(r["max_lon"] for r in rows)],
    ]


def _add_road(m, geometries, color, opacity, tooltip, name=None):
    features = [{"type": "Feature", "properties": {}, "geometry": g} for g in geometries]
    folium.GeoJson(
        {"type": "FeatureCollection", "features": features}, name=name, tooltip=tooltip,
        style_function=lambda _: {"color": color, "weight": 5, "opacity": opacity},
    ).add_to(m)


def _add_area(m, area, style, tooltip):
    folium.GeoJson(json.loads(area["geojson"]), tooltip=tooltip, style_function=lambda _: style).add_to(m)


def _label_spot(geometries, placed, map_width):
    """A point [lon, lat] on the road where its label does not cover the placed ones, if there is any."""
    lines = [l for g in geometries for l in (g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]])]
    lines.sort(key=len, reverse=True)
    spots = [l[len(l) // 2] for l in lines] + [lines[0][len(lines[0]) * k // 8] for k in (2, 6, 1, 7)]

    def clearance(spot):  # above 1: far enough apart sideways or vertically
        gaps = (max(abs(spot[0] - x) / 0.085, abs(spot[1] - y) * 1.6 / 0.04) / map_width for x, y in placed)
        return min(gaps, default=9)

    return next((s for s in spots if clearance(s) > 1), None) or max(spots, key=clearance)


def _add_label(m, road, color, spot):
    folium.Marker(spot[1::-1], icon=folium.DivIcon(icon_size=(0, 0), html=(
        f'<div style="position:absolute;transform:translate(-50%,-50%);background:{color};color:#fff;border:1px solid #fff;'
        f'font:bold 11px sans-serif;padding:1px 4px;border-radius:3px">{road}</div>'
    ))).add_to(m)


def _roads_legend(entries, note):
    """Legend of render_roads_map; entries: list of (color, road, category name, [districts])."""
    items = "".join(
        f'<div style="display:flex;margin-top:6px">'
        f'<span style="flex:none;width:24px;height:5px;margin:7px 8px 0 0;background:{color}"></span>'
        f"<span><b>{html.escape(road)}</b> – {html.escape(category)}<br>"
        f'<span style="color:#555">{html.escape(", ".join(districts))}</span></span></div>'
        for color, road, category, districts in entries
    )
    return Legend(f'<b>Legend</b>{items}<div style="margin-top:6px;color:#555">{html.escape(note)}</div>', 250, 1.4)


def _patrol_legend(post, patrol, areas, neighbours, colors, categories, missing):
    """Legend of render_patrol_map: car, patrolled area, trips, roads by category and notes."""
    def row(content):
        return f'<div style="margin-top:4px">{content}</div>'

    def swatch(border, alpha):
        return (
            f'<span style="display:inline-block;width:14px;height:9px;border:1px {border};'
            f'background:rgba(26,115,232,{alpha});margin-right:4px"></span>'
        )

    chips = {}
    for road, color in colors.items():
        chips.setdefault(categories[road], []).append(
            f'<span style="white-space:nowrap;margin-right:8px"><span style="display:inline-block;width:16px;height:0;'
            f'vertical-align:middle;margin-right:3px;border-top:5px solid {color}"></span>{road}</span>'
        )
    notes = [
        "No roads named: the whole area is patrolled." if not patrol["roads"] else "",
        "No town or powiat named: roads shown across the voivodeship." if patrol["whole_woj"] else "",
        f"Missing (named in the post, not in the map data for this area): {', '.join(missing)}." if missing else "",
        f"District not recognised: {', '.join(patrol['unknown'])}." if patrol["unknown"] else "",
        "Also trips to neighbouring powiats (not drawn: no powiat named)." if patrol["trips"] and not neighbours else "",
    ]
    title = next((i for i in post["Post text"] if re.search(r"\(\s*woj", i, re.I)), post["Post text"][0]).strip()
    area_names = ", ".join(a["label"] for a in sorted(areas, key=lambda a: (len(a["code"]), a["label"])))
    trip_names = ", ".join(n["label"].removeprefix("Powiat ") for n in neighbours)
    body = f"<b>{html.escape(title)}</b><br>Plate: {html.escape(post['plate'] or '-')}"
    body += row(swatch("dashed #444", ".35") + html.escape(area_names))
    if neighbours:
        body += row(f"{swatch('dotted #666', '.1')}Trips to neighbouring powiats: {html.escape(trip_names)}")
    body += "".join(row(f"<b>{html.escape(kind)}</b><br>{''.join(roads)}") for kind, roads in chips.items())
    body += "".join(f'<div style="margin-top:4px;color:#555">{html.escape(n)}</div>' for n in notes if n)
    return Legend(body, 290, 1.5)


# ---------------------------------------------------------------- the two maps

def render_roads_map(road_districts, m=None, clip_to_districts=True, render_html=True):
    """Draw each road as a single map layer and return the folium.Map.

    road_districts: list of dicts {road mark: district or [districts]}, for example
        [{"A4": ["Województwo Dolnośląskie", "Powiat wrocławski"]}]
    A district is a name with its level (Województwo / Powiat / Gmina) or a TERYT code ("02", "0223", "0264011").
    Several districts for one road are combined (OR).
    clip_to_districts=False draws the whole road and uses the districts only as a label.
    """
    roads = {}
    for entry in road_districts:
        for road, districts in entry.items():
            roads.setdefault(road, []).extend([districts] if isinstance(districts, str) else districts)

    road_codes = dict.fromkeys(roads, ())
    if clip_to_districts:
        lookup = load_district_lookup()
        for road, districts in roads.items():
            road_codes[road] = tuple(sorted({c for d in districts for c in resolve_district(d, lookup)}))

    rows = load_roads(road_codes)
    if not rows:
        raise ValueError(f"No geometry found for {list(roads)} in the requested districts.")
    pieces, categories = _group_by_road(rows), _category_names(rows)
    missing = [road for road in roads if road not in pieces]
    if missing:
        print(f"WARNING: no geometry found for: {', '.join(missing)}")

    if m is None:
        # prefer_canvas draws on one canvas instead of one SVG element per segment.
        m = folium.Map(tiles="OpenStreetMap", prefer_canvas=True)
    legend_entries = []
    for i, road in enumerate(roads):  # input order, so each road keeps its colour between runs
        if road not in pieces:
            continue
        color = ROAD_COLORS[i % len(ROAD_COLORS)]
        districts = list(dict.fromkeys(roads[road]))
        legend_entries.append((color, road, categories[road], districts))
        _add_road(m, pieces[road], color, 0.8, f"{road} – {', '.join(districts)}", name=road)

    note = "Only the parts inside these districts are drawn." if clip_to_districts else "Whole roads are drawn."
    _roads_legend(legend_entries, note).add_to(m)
    m.fit_bounds(_bounds(rows))
    if render_html:
        displayHTML(m._repr_html_())
    return m


def render_patrol_map(df, row_index=0, post_id=None, render_html=True):
    """Draw the patrolled districts and roads of one post in df and return the folium.Map.

    row_index: 0 is the newest post, 1 the one before it, ...
    post_id: a "Post ID" from df, to pick that post instead.
    """
    posts, lookup = _together(lambda: load_posts(df), load_district_lookup)
    if post_id is not None:
        row_index = next((i for i, p in enumerate(posts) if str(p["Post ID"]) == str(post_id)), None)
        if row_index is None:
            raise ValueError(f"Post {post_id} is not in df.")

    post = posts[row_index]
    print(f"Row {row_index} of {len(posts)}: post {post['Post ID']}, plate {post['plate']}\n{post['URL']}")
    patrol = parse_patrol(post["Post text"], lookup)
    if patrol is None or not patrol["codes"]:
        raise ValueError(f"Row {row_index} does not name a patrolled area: {post['Post text']}")
    print(f"Text:  {patrol['text']}\nRoads: {', '.join(patrol['roads']) or '-'}")

    # "Wycieczki na sąsiednie powiaty": the powiats around the patrolled one (or around the town's powiat).
    codes = tuple(patrol["codes"])
    around = tuple(sorted({c[:4] for c in codes if len(c) >= 4})) if patrol["trips"] else ()
    areas, neighbours, rows, _ = _together(
        lambda: load_areas(codes),
        lambda: load_neighbours(around),
        lambda: load_roads(dict.fromkeys(patrol["roads"], codes)),
        load_category_names,
    )
    pieces, categories = _group_by_road(rows), _category_names(rows)
    drawn = [road for road in patrol["roads"] if road in pieces]
    missing = [road for road in patrol["roads"] if road not in pieces]  # listed, not replaced or drawn elsewhere
    colors = {road: PATROL_COLORS[i % len(PATROL_COLORS)] for i, road in enumerate(drawn)}
    print(f"Missing: {', '.join(missing) or '-'}")
    if neighbours:
        print(f"Trips: {', '.join(n['label'] for n in neighbours)}")

    m = folium.Map(tiles="OpenStreetMap", prefer_canvas=True, zoom_snap=0.25)  # finer zoom steps fit the area tighter
    for n in neighbours:  # same colour as the patrolled area, but fainter
        _add_area(m, n, TRIPS_STYLE, f"{n['label']} (trips)")
    for a in sorted(areas, key=lambda a: len(a["code"])):
        _add_area(m, a, AREA_STYLE, a["label"])

    bounds = _bounds(areas + neighbours)
    placed = []  # label positions used so far
    for road, color in reversed(colors.items()):  # posts name motorways first: drawn last, they stay on top
        _add_road(m, pieces[road], color, 0.85, f"{road} – {categories[road]}")
        spot = _label_spot(pieces[road], placed, bounds[1][1] - bounds[0][1])
        placed.append(spot[:2])
        _add_label(m, road, color, spot)

    _patrol_legend(post, patrol, areas, neighbours, colors, categories, missing).add_to(m)
    m.fit_bounds(bounds, padding_top_left=(310, 10))  # keep the area clear of the legend
    if render_html:
        displayHTML(m._repr_html_())
    return m
