# кандидаты и итоговый скор: co-visit + история пользователя + популярность
from __future__ import annotations

import numpy as np
from scipy import sparse

from .features import Catalog

_EMPTY = np.array([], dtype=np.int32)      # пустышка (чтобы не плодить пустые массивы в цикле)


# [ * ] для каждого якоря - до top_n соседей по co-visit (косинус), только из его группы
#       возвращает: {код якоря: (коды соседей, их косинусы)} - уже по убыванию скора
def covisit_neighbors(m: sparse.csr_matrix, cat: Catalog, anchor_codes,
                      top_n: int = 200, batch: int = 256) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    anchor_codes = np.asarray(anchor_codes, dtype=np.int32)
    group = cat.group
    out: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    # идём батчами по 256 якорей - иначе m[A] @ m.T съест память
    for s in range(0, len(anchor_codes), batch):
        A = anchor_codes[s:s + batch]
        S = (m[A] @ m.T).tocsr()        # (batch, n_items): строка a = косинусы a со всеми item-ами
                                        # (кто вместе смотрел a - тот "голосует" за похожие item-ы, а нормировка даёт кос.)
        for ri, a in enumerate(A):
            lo, hi = S.indptr[ri], S.indptr[ri + 1]   # nonzero-элементы строки (без .toarray()!)
            cols = S.indices[lo:hi]
            vals = S.data[lo:hi]

            keep = (group[cols] == group[a]) & (cols != a)   # только та же группа и не сам якорь
            cols, vals = cols[keep], vals[keep]
            if len(cols) > top_n:
                part = np.argpartition(-vals, top_n)[:top_n] # top_n за O(n), без полной сортировки
                cols, vals = cols[part], vals[part]
            order = np.argsort(-vals)
            out[int(a)] = (cols[order].astype(np.int32), vals[order].astype(np.float32))
    return out
