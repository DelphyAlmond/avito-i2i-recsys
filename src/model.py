# кандидаты и итоговый скор: co-visit + история пользователя + популярность
from __future__ import annotations

import numpy as np
from scipy import sparse

from .config import Params
from .features import Catalog, UserHistory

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


# [ ! ] топ-k кодов на каждый запрос: смешиваем 4 сигнала (co-visit, история юзера, свежесть, популярность)
#       requests: DataFrame с anchor_code, group, user_code (+ user_id - для исключений)
#       cb_map: user_id -> коды item-ов, которым пользователь уже писал (их нельзя показывать)
def score_requests(requests, *, cat: Catalog, m, pop: np.ndarray, pop_top: dict,
                   hist: UserHistory, user_index, cb_map: dict, neighbors: dict,
                   p: Params) -> list[np.ndarray]:
    out: list[np.ndarray] = []
    group = cat.group

    for r in requests.itertuples(index=False):
        a = int(r.anchor_code)
        g = int(r.group)
        gc = cat.group[a] if a >= 0 else -1
        excl = cb_map.get(r.user_id, _EMPTY)

        # 5 списков-каналов, пока пустые (потом склеим и посчитаем один общий скор)
        cols = [np.array([a], dtype=np.int32)]      # кандидаты (первым кладём якорь - потом отфильтруем)
        cov = [np.zeros(1, dtype=np.float32)]       # косинус co-visit
        uw = [np.zeros(1, dtype=np.float32)]        # вес юзера на item-е (из истории)
        rec = [np.zeros(1, dtype=np.float32)]       # свежесть просмотра (0..1)
        fav = [np.zeros(1, dtype=np.float32)]       # 1 если item был в избранном у юзера (иначе 0)

        # 1) co-visit соседи якоря (они уже в той же группе)
        cc, cv = neighbors.get(a, (_EMPTY, _EMPTY))
        if len(cc):
            cols.append(cc); cov.append(cv)
            uw.append(np.zeros(len(cc), dtype=np.float32))
            rec.append(np.zeros(len(cc), dtype=np.float32))
            fav.append(np.zeros(len(cc), dtype=np.float32))

        # 2) история самого пользователя в этой же группе (самый сильный сигнал)
        uc = int(r.user_code)
        if uc >= 0:      # -1 = юзера нет в истории (холодный)
            lo, hi = hist.start[uc], hist.start[uc + 1]
            its = hist.items[lo:hi]
            ws = hist.w[lo:hi]

            msk = group[its] == g        # только та же группа, что у якоря
            its_g, ws_g = its[msk], ws[msk]
            lv = hist.last_view_t[lo:hi][msk]
            fv = hist.is_fav[lo:hi][msk]

            if len(its_g) > p.user_top:  # если item-ов слишком много - оставляем top по весу
                sel = np.argpartition(-ws_g, p.user_top)[:p.user_top]
                its_g, ws_g, lv, fv = its_g[sel], ws_g[sel], lv[sel], fv[sel]

            if len(its_g):
                age_h = (p.cutoff_us - lv) / 3.6e9       # возраст просмотра в часах (us -> h)
                rec_u = np.where(np.isnan(age_h), 0.0,
                                 1.0 / (1.0 + np.maximum(age_h, 0) / 24.0)).astype(np.float32)
                cols.append(its_g.astype(np.int32))
                cov.append(np.zeros(len(its_g), dtype=np.float32))
                uw.append(ws_g.astype(np.float32))
                rec.append(rec_u)
                fav.append(fv.astype(np.float32))

        # 3) популярные в группе (fallback: если своих/похожих совсем мало)
        pt = pop_top.get(g, _EMPTY)
        if len(pt):
            pt_k = pt[:p.pop_top_n]
            cols.append(pt_k)
            cov.append(np.zeros(len(pt_k), dtype=np.float32))
            uw.append(np.zeros(len(pt_k), dtype=np.float32))
            rec.append(np.zeros(len(pt_k), dtype=np.float32))
            fav.append(np.zeros(len(pt_k), dtype=np.float32))

        if not cols:
            out.append(_EMPTY)
            continue

        # склеиваем каналы в один список кандидатов
        items = np.concatenate(cols)
        f_cov = np.concatenate(cov)
        f_uw = np.concatenate(uw)
        f_rec = np.concatenate(rec)
        f_fav = np.concatenate(fav)

        # один и тот же item мог прийти из разных каналов -> сливаем дубли (берём max признака)
        uniq, inv = np.unique(items, return_inverse=True)
        u_cov = np.zeros(len(uniq), dtype=np.float32)
        u_uw = np.zeros(len(uniq), dtype=np.float32)
        u_rec = np.zeros(len(uniq), dtype=np.float32)
        u_fav = np.zeros(len(uniq), dtype=np.float32)
        np.maximum.at(u_cov, inv, f_cov)
        np.maximum.at(u_uw, inv, f_uw)
        np.maximum.at(u_rec, inv, f_rec)
        np.maximum.at(u_fav, inv, f_fav)


        # жёсткие фильтры выдачи: не сам якорь, не "уже писал", та же группа
        ok = uniq != a
        if len(excl):
            ok &= ~np.isin(uniq, excl)
        ok &= group[uniq] == gc
        uniq, u_cov, u_uw, u_rec, u_fav = uniq[ok], u_cov[ok], u_uw[ok], u_rec[ok], u_fav[ok]

        # итоговый скор (линейная смесь; log1p(pop) - чтобы популярность не забивала всё)
        score = (p.w_cov * u_cov
                 + p.w_user * (u_uw / (1.0 + u_uw))   # вес юзера "сжимаем" в 0..1 (иначе он в десятках и всё забивает)
                 + p.w_rec * u_rec
                 + p.w_fav * u_fav                    # отдельный маленький буст, если item лежал в избранном
                 + p.w_pop * (np.log1p(pop[uniq]) / 10.0))

        order = np.argsort(-score, kind="stable")
        top = uniq[order[:p.k]].tolist()

        # если кандидатов меньше k - добираем популярными (не нарушая фильтры; берём из pt)
        if len(top) < p.k:
            used = set(top)
            excl_set = set(int(x) for x in excl) if len(excl) else set()
            for c in pt:       # ещё раз проходимся по популярным группы
                c = int(c)
                if c in used or c == a or c in excl_set or group[c] != gc:
                    continue
                top.append(c)
                if len(top) >= p.k:
                    break
        out.append(np.asarray(top, dtype=np.int32))
    return out
