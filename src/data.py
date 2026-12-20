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


def load_requests(con, name: str = "requests") -> pd.DataFrame:
    # просто читаем parquet как есть (requests / requests_extra)
    return con.sql(f"SELECT * FROM read_parquet('{DATA_DIR}/{name}.parquet')").df()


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


def load_contacted_before(con, cutoff_us: int) -> pd.DataFrame:
    # кто кому уже писал СТРОГО до отсечения -> эти пары (user, item) нельзя показывать в ответе
    return con.sql(f"""
        SELECT DISTINCT user_id, item_id
        FROM read_parquet('{DATA_DIR}/history.parquet')
        WHERE event_type = 'first_text_message'
          AND event_time_offset_us < {cutoff_us}
    """).df()


def load_contacts_between(con, start_us: int, end_us: int) -> pd.DataFrame:
    # первые сообщения продавцу в окне (t0, t0+24ч] - это и есть наш таргет (Ground Truth)
    return con.sql(f"""
        SELECT DISTINCT user_id, item_id
        FROM read_parquet('{DATA_DIR}/history.parquet')
        WHERE event_type = 'first_text_message'
          AND event_time_offset_us >= {start_us}
          AND event_time_offset_us < {end_us}
    """).df()


def load_view_requests(con, start_us: int, end_us: int) -> pd.DataFrame:
    # просмотры за окно: уник. пары (user, anchor) + время последнего просмотра -> "запросы" для proxy
    return con.sql(f"""
        SELECT user_id, item_id AS anchor_item_id, max(event_time_offset_us) AS anchor_view_offset_us
        FROM read_parquet('{DATA_DIR}/history.parquet')
        WHERE event_type = 'view'
          AND event_time_offset_us > {start_us}
          AND event_time_offset_us <= {end_us}
        GROUP BY 1, 2
        ORDER BY 1, 2      -- фикс. порядок: иначе duckdb отдаёт строки как попало и sample(seed=42) не воспроизводим
    """).df()
