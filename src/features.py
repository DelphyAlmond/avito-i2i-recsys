# каталог (item_id <-> код), матрица item×user, популярность, история пользователя
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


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
