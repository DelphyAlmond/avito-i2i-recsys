# чтение parquet + агрегации на стороне duckdb (файлы читаются напрямую)
from __future__ import annotations

import duckdb
import pandas as pd

from .config import DATA_DIR, Params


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


# [ * ] взвешенные пары (user, item) в окне (cutoff - lookback, cutoff]
#       вес события = вес его типа * exp(-ln2 * (cutoff - t) / half_life)
def aggregate_events(con, p: Params) -> pd.DataFrame:
    # 1) тип события -> вес, 2) затухание по времени, 3) сворачиваем всё в пару user-item
    rows = con.sql(f"""
        SELECT user_id, item_id,
               SUM(CASE event_type
                       WHEN 'view' THEN {p.w_view}
                       WHEN 'favorite' THEN {p.w_favorite}
                       WHEN 'first_text_message' THEN {p.w_contact}
                   END * exp(-{p.ln2} * ({p.cutoff_us} - event_time_offset_us) / {p.half_life_us})) AS w,
               max(event_time_offset_us) AS last_t,     -- когда юзер последний раз трогал этот item
               max(CASE WHEN event_type = 'view' THEN event_time_offset_us END) AS last_view_t,  -- только просмотр (для "свежести")
               max(CASE WHEN event_type = 'favorite' THEN 1 ELSE 0 END) AS is_fav,
               max(CASE WHEN event_type = 'first_text_message' THEN 1 ELSE 0 END) AS is_contact
        FROM read_parquet('{DATA_DIR}/history.parquet')
        WHERE event_time_offset_us > {p.cutoff_us - p.lookback_us}     -- строго после начала окна
          AND event_time_offset_us <= {p.cutoff_us}                    -- и не позже момента отсечения
        GROUP BY 1, 2
        ORDER BY 1, 2    -- без этого duckdb отдаёт строки в случайном порядке (параллельная агрегация):
                         -- user_code нумеруются по-разному от запуска к запуску, и ответы "плывут" на ~0.01% строк
    """).df()
    return rows
