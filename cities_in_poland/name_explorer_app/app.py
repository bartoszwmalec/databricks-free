"""Databricks App: choose a repeated place name and see every place that has it on a map.

Reads the places table through a SQL warehouse, as the app's own service principal.
"""
import logging
import os
import threading
import time

from databricks import sql
from databricks.sdk.core import Config
from fastapi import FastAPI
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import HTMLResponse

from explorer_page import QUERY, build_page

PLACES_TABLE = os.environ["PLACES_TABLE"]
WAREHOUSE_ID = os.environ["DATABRICKS_WAREHOUSE_ID"]
START_NAME = "Zawada"
REFRESH_SECONDS = 3600  # the table is read again when the page is older than this

cfg = Config()
app = FastAPI()
app.add_middleware(GZipMiddleware)
lock = threading.Lock()
cache = {"page": None, "built_at": 0.0}


def read_places():
    with sql.connect(
        server_hostname=cfg.host.removeprefix("https://"),
        http_path=f"/sql/1.0/warehouses/{WAREHOUSE_ID}",
        credentials_provider=lambda: cfg.authenticate,
    ) as connection, connection.cursor() as cursor:
        cursor.execute(QUERY.format(table=PLACES_TABLE))
        return cursor.fetchall()


def current_page():
    """The page, built again when it is older than REFRESH_SECONDS; None if the table was never read."""
    with lock:
        if cache["page"] is None or time.time() - cache["built_at"] > REFRESH_SECONDS:
            try:
                cache.update(page=build_page(read_places(), START_NAME), built_at=time.time())
            except Exception:
                logging.exception("Could not read %s", PLACES_TABLE)
        return cache["page"]


# Read the table right away, so the first visitor does not wait for the warehouse
threading.Thread(target=current_page, daemon=True).start()


@app.get("/", response_class=HTMLResponse)
def index():
    page = current_page()
    if page is None:
        return HTMLResponse("<p>The places table could not be read. The app log has the details.</p>", 503)
    return page
