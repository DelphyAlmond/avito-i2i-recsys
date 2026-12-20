# чтение parquet + агрегации на стороне duckdb (файлы читаются напрямую)
from __future__ import annotations

import duckdb
import pandas as pd

from .config import DATA_DIR


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute("SET threads=4")            # 4 потока - быстрее, но машина не умирает
    con.execute("SET memory_limit='8GB'")   # ограничиваем память, чтобы не съело всё
    return con


def load_catalog(con) -> pd.DataFrame:
    return con.sql(f"""
        SELECT item_id, microcat_id, location_id, region_id
        FROM read_parquet('{DATA_DIR}/catalog.parquet')
    """).df()
