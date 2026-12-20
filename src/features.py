# каталог (item_id <-> код), матрица item×user, популярность, история пользователя
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize


class Catalog:
    # [ * ] каталог: item_id -> код строки 0..n-1 + группа (microcat, region) + локация
    def __init__(self, df: pd.DataFrame):
        self.item_ids = df["item_id"].to_numpy(np.int32)
        self.index = pd.Index(self.item_ids)        # для быстрого id -> код (get_indexer)

        mc = df["microcat_id"].to_numpy(np.int64)
        reg = df["region_id"].fillna(-2**31).to_numpy(np.int64)  # NULL-регион = отдельное значение (иначе NaN ломает ключ)
        key = mc * (2**32) + (reg + 2**31)                       # склеиваем 2 числа в 1 ключ (сдвиг + смещение)
        _, group = np.unique(key, return_inverse=True)           # key -> номер группы 0..2290
        self.group = group.astype(np.int32)
        self.n_groups = int(self.group.max()) + 1
        self.location = df["location_id"].to_numpy(np.int32)

    def codes(self, item_ids) -> np.ndarray:
        # item_id -> код строки; -1 если объявления нет в каталоге
        return self.index.get_indexer(np.asarray(item_ids)).astype(np.int32)

    def group_sizes(self) -> np.ndarray:
        return np.bincount(self.group, minlength=self.n_groups)


@dataclass
class PreparedEvents:
    # события, приведённые к кодам: item_code, user_code + признаки пары
    df: pd.DataFrame
    users: pd.Index

    @property
    def n_users(self) -> int:
        return len(self.users)


# [ * ] м.-ца [ item x user ] со взвешенными взаимодействиями
#       L2-норм. по строкам (скалярное произведение строк = косинусная близость)
def build_item_user_matrix(prep_ev: PreparedEvents, n_items: int) -> sparse.csr_matrix:
    event = prep_ev.df
    m = sparse.csr_matrix(                          # разреж. м. в формате CSR
        (event["w"].to_numpy(np.float32),           # w - вес пары (после затухания), он же значение в ячейке
         (event["item_code"].to_numpy(np.int32),    # item_c. - строка м.-цы
          event["user_code"].to_numpy(np.int32))),  # user_c. - столбец (по нему и считаем похожесть)
        shape=(n_items, prep_ev.n_users),           # число строк = кол-во item-ов, число столбцов = пользователи
    )
    return normalize(m, norm="l2", axis=1)          # кос. нормировка -> косинус


# [ * ] взвеш. популярность: сумма весов всех событий item-а
def item_popularity(prep_ev: PreparedEvents, n_items: int) -> np.ndarray:
    return np.bincount(prep_ev.df["item_code"].to_numpy(),
                       weights=prep_ev.df["w"].to_numpy(), minlength=n_items).astype(np.float32)


# [ * ] для каждой группы - top_n самых популярных кодов (по убыванию)
def top_popular_per_group(pop: np.ndarray, cat: Catalog, top_n: int = 100) -> dict[int, np.ndarray]:
    order = np.lexsort((-pop, cat.group))       # сортировка: сначало группа, внутри неё - по убыв. популярности
    g_sorted = cat.group[order]
    offsets = np.searchsorted(g_sorted, np.arange(cat.n_groups + 1))   # где начинается/кончается каждая группа
    return {g: order[offsets[g]:min(offsets[g] + top_n, offsets[g + 1])].astype(np.int32)
            for g in range(cat.n_groups)}


@dataclass
class UserHistory:
    # плоские массивы "пользователь -> его объявления" (по убыванию веса), чтобы не таскать словари
    start: np.ndarray        # offsets по user_code (длина n_users+1)
    items: np.ndarray        # int32 коды объявлений
    w: np.ndarray            # float32 вес
    last_view_t: np.ndarray  # время последнего просмотра (us), бывает NaN (если были только fav/контакт)
    is_fav: np.ndarray       # int8: 0/1 - было ли в избранном


def build_user_history(prep_ev: PreparedEvents) -> UserHistory:
    event = prep_ev.df.sort_values(["user_code", "w"], ascending=[True, False]).reset_index(drop=True)
    start = np.searchsorted(event["user_code"].to_numpy(), np.arange(prep_ev.n_users + 1))
    return UserHistory(
        start=start.astype(np.int64),
        items=event["item_code"].to_numpy(np.int32),
        w=event["w"].to_numpy(np.float32),
        last_view_t=event["last_view_t"].to_numpy(),
        is_fav=event["is_fav"].to_numpy(np.int8),
    )
