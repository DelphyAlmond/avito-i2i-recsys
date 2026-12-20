# боевой прогон: answer.csv (requests) и answer_extra.csv (requests_extra) + проверка формата
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .config import PROJECT_ROOT, TEST
from . import data, pipeline


# [ * ] проверка формата и правил выдачи (векторно - иначе 539k строк будут считаться вечно)
def check_answer(path, req: pd.DataFrame, cat, cb_map: dict) -> None:
    df = pd.read_csv(path, dtype={"request_id": str, "item_ids": str}).fillna({"item_ids": ""})
    assert list(df.columns) == ["request_id", "item_ids"], df.columns
    assert df["request_id"].is_unique
    assert set(df["request_id"]) == set(req["request_id"].astype(str)), "не все request_id на месте"

    # разворачиваем "список через пробел" в плоские массивы: (строка-владелец, item)
    toks = df["item_ids"].str.split()
    lens = toks.str.len().to_numpy()
    n_rows = len(df)
    flat_items = np.fromiter((int(t) for s in toks for t in s), dtype=np.int64, count=int(lens.sum()))
    owner = np.repeat(np.arange(n_rows), lens)       # к какой строке относится каждый токен

    codes = cat.codes(flat_items)                    # item_id -> код каталога (-1 если нет)
    base_code = np.repeat(cat.codes(req["anchor_item_id"].to_numpy()), lens)
    valid = codes >= 0

    # флаги нарушений по строкам (bad[row] = True, если в этой строке что-то не так)
    bad = lens > 10                                  # больше 10 item-ов
    if (~valid).any():
        bad |= np.bincount(owner[~valid], minlength=n_rows) > 0     # item-ы не из каталога

    # не та же группа (microcat+region), что у якоря
    not_same_group = valid & (cat.group[np.maximum(codes, 0)] != cat.group[np.maximum(base_code, 0)])
    bad |= np.bincount(owner[not_same_group], minlength=n_rows) > 0

    # сам якорь в ответе
    is_anchor = valid & (codes == base_code)
    bad |= np.bincount(owner[is_anchor], minlength=n_rows) > 0

    # дубли внутри строки: склеиваем (owner, code) в один ключ и сортируем
    key = owner.astype(np.int64) * (1 << 32) + (codes.astype(np.int64) + (1 << 31))
    sk = np.sort(key[valid])
    dup_rows = owner[valid][np.r_[False, sk[1:] == sk[:-1]]] if len(sk) > 1 else np.array([], dtype=int)
    bad |= np.bincount(dup_rows, minlength=n_rows) > 0

    # "уже писал продавцу": ключи (user, code) собираем в set и проверяем каждый токен
    excl_set = {int(u) * (1 << 32) + int(c) for u, arr in cb_map.items() for c in arr}
    if excl_set and len(flat_items):
        uid_rep = np.repeat(req["user_id"].to_numpy(np.int64), lens)
        k2 = uid_rep * (1 << 32) + codes.astype(np.int64)


        hit = np.fromiter((int(k) in excl_set for k in k2), dtype=bool, count=len(k2)) & valid
        bad |= np.bincount(owner[hit], minlength=n_rows) > 0

    print(f"{path.name}: строк={n_rows}, нарушений={int(bad.sum())}, "
          f"средняя длина={lens.mean():.2f}, пустых={int((lens == 0).sum())}, короче 10={int((lens < 10).sum())}")


def main():
    t0 = time.time()
    con = data.connect()
    p = TEST
    pipe = pipeline.prepare_pipeline(con, p)

    cat = pipe["cat"]
    prep_ev = pipe["prep_ev"]
    m = pipe["m"]
    pop = pipe["pop"]
    pop_top = pipe["pop_top"]
    hist = pipe["hist"]
    user_index = prep_ev.users

    reqs = data.load_requests(con, "requests")
    reqs_extra = data.load_requests(con, "requests_extra")

    # кодируем якоря/группы/юзеров (в запросах нет кодов - они нужны для матрицы и фильтров)
    for df in (reqs, reqs_extra):
        df["anchor_code"] = cat.codes(df["anchor_item_id"].to_numpy())
        df["group"] = cat.group[df["anchor_code"].to_numpy()]
        df["user_code"] = user_index.get_indexer(df["user_id"].to_numpy()).astype(np.int32)

    print(f"requests: {len(reqs)}, requests_extra: {len(reqs_extra)}, "
          f"якорей не из каталога: {(reqs['anchor_code'] < 0).sum()} / {(reqs_extra['anchor_code'] < 0).sum()}")

    # кому уже писали (для исключения из выдачи) - сразу по всем юзерам из обоих файлов
    cb_map = pipeline.build_cb_map(con, cat, p.cutoff_us,
                                   user_ids=np.union1d(reqs["user_id"].to_numpy(), reqs_extra["user_id"].to_numpy()))
    print(f"cb_map: {len(cb_map)} пользователей с историей контактов ({time.time()-t0:.0f}s)")

    for name, df in (("requests", reqs), ("requests_extra", reqs_extra)):
        ans = pipeline.predict_answers(df, cat=cat, m=m, pop=pop, pop_top=pop_top, hist=hist,
                                       user_index=user_index, cb_map=cb_map, p=p,
                                       log=lambda msg, n=name: print(f"[{n}] {msg}", flush=True))

        # собираем ответ: request_id + item_ids через пробел (коды -> исходные item_id)
        id_by_code = cat.item_ids
        rows = []
        for rid, arr in zip(df["request_id"], ans):
            ids = [str(int(id_by_code[c])) for c in arr] if arr is not None and len(arr) else []
            rows.append((rid, " ".join(ids)))
        out = pd.DataFrame(rows, columns=["request_id", "item_ids"])

        fname = "answer.csv" if name == "requests" else "answer_extra.csv"
        path = PROJECT_ROOT / fname
        out.to_csv(path, index=False, encoding="utf-8")
        print(f"{fname} записан ({time.time()-t0:.0f}s)")
        check_answer(path, df, cat, cb_map)


if __name__ == "__main__":
    main()
