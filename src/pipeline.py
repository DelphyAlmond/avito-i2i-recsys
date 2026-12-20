# сборка всех структур под момент отсечения + предсказание по батчам якорей
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .config import Params
from .features import (Catalog, PreparedEvents, build_item_user_matrix, build_user_history,
                       item_popularity, top_popular_per_group)
from . import data


def prepare_pipeline(con, p: Params, log=print):
    # > сбор структур под p.cutoff_us (момент отсечения)
    t0 = time.time()

    cat = Catalog(data.load_catalog(con))
    log(f"catalog: {len(cat.item_ids)} объявлений, {cat.n_groups} групп ({time.time()-t0:.1f}s)")

    event = data.aggregate_events(con, p)

    # оставляем только item-ы из каталога (~21% событий - это объявления, которых нет в каталоге, их кодировать нечем)
    event = event.copy()
    event["item_code"] = cat.codes(event["item_id"].to_numpy())
    event = event[event["item_code"] >= 0].reset_index(drop=True)

    # кодируем пользователей: user_id -> 0..n-1 (столбцы матрицы)
    user_codes, users = pd.factorize(event["user_id"].to_numpy())
    event["user_code"] = user_codes.astype(np.int32)
    prep_ev = PreparedEvents(event, pd.Index(users))

    log(f"events: {len(event)} пар user×item, {prep_ev.n_users} пользователей ({time.time()-t0:.1f}s)")

    m = build_item_user_matrix(prep_ev, len(cat.item_ids))
    pop = item_popularity(prep_ev, len(cat.item_ids))
    pop_top = top_popular_per_group(pop, cat, top_n=max(100, p.pop_top_n))
    hist = build_user_history(prep_ev)
    log(f"matrix M {m.shape} nnz={m.nnz}; история пользователей готова ({time.time()-t0:.1f}s)")

    return {"cat": cat, "prep_ev": prep_ev, "m": m, "pop": pop, "pop_top": pop_top, "hist": hist}


# [ * ] user_id -> массив кодов item-ов, которым он уже писал продавцу до cutoff (их нельзя рекомендовать)
def build_cb_map(con, cat: Catalog, cutoff_us: int, user_ids=None) -> dict:
    cb = data.load_contacted_before(con, cutoff_us)
    cb["item_code"] = cat.codes(cb["item_id"].to_numpy())
    cb = cb[cb["item_code"] >= 0]       # item-ы вне каталога нам не нужны

    if user_ids is not None:            # если передали список юзеров - фильтруем (не тащим всех)
        cb = cb[cb["user_id"].isin(set(np.asarray(user_ids).tolist()))]

    return {int(u): g["item_code"].to_numpy(np.int32)
            for u, g in cb.groupby("user_id")}


# [ ! ] предсказания для реквестов: пока ЗАГЛУШКА (батч-проход допишу после score_requests)
def predict_answers(requests: pd.DataFrame, *, cat: Catalog, m, pop, pop_top, hist, user_index,
                    cb_map: dict, p: Params, batch_anchors: int = 256, log=None) -> list[np.ndarray]:
    raise NotImplementedError("predict_answers: ещё не написана (нужен score_requests + батч-проход)")
