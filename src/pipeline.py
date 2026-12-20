# сборка всех структур под момент отсечения + предсказание по батчам якорей
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .config import Params
from .features import (Catalog, PreparedEvents, build_item_user_matrix, build_user_history,
                       item_popularity, top_popular_per_group)
from . import data, model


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


# [ ! ] предсказания для реквестов (нужны колонки anchor_code, group, user_code, user_id).
#       идём батчами по уникальным якорям: для батча считаем co-visit соседей, сразу скорим
#       все запросы этого батча и выбрасываем соседей (экономия памяти)
def predict_answers(requests: pd.DataFrame, *, cat: Catalog, m, pop, pop_top, hist, user_index,
                    cb_map: dict, p: Params, batch_anchors: int = 256, log=None) -> list[np.ndarray]:
    n = len(requests)
    res: list[np.ndarray | None] = [None] * n   # ответы кладём по исходному индексу запроса

    # сортируем запросы по якорю, чтобы запросы с одним якорем шли подряд
    anchors = requests["anchor_code"].to_numpy()
    order = np.argsort(anchors, kind="stable")
    uniq, starts = np.unique(anchors[order], return_index=True)
    bounds = list(starts) + [n]

    t0 = time.time()
    for bi in range(0, len(uniq), batch_anchors):
        A = uniq[bi:bi + batch_anchors]      # якоря текущего батча
        nb = model.covisit_neighbors(m, cat, A, top_n=p.covisit_top, batch=batch_anchors)

        # все позиции запросов, у которых якорь из этого батча
        idxs = np.concatenate([order[bounds[i]:bounds[i + 1]]
                               for i in range(bi, min(bi + batch_anchors, len(uniq)))])
        sub = requests.iloc[idxs].reset_index(drop=True)

        tops = model.score_requests(sub, cat=cat, m=m, pop=pop, pop_top=pop_top, hist=hist,
                                    user_index=user_index, cb_map=cb_map, neighbors=nb, p=p)
        for k_, i_ in enumerate(idxs):
            res[int(i_)] = tops[k_]

        if log and (bi // batch_anchors) % 40 == 0:
            log(f"  anchors {bi}/{len(uniq)} ({time.time()-t0:.0f}s)")
    return res  # type: ignore
