# proxy-валидация: сдвигаем "сейчас" на 7 дней назад и меряем NDCG@10 / Recall@100 на своих же данных
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .config import PROXY, PROJECT_ROOT
from . import data, pipeline
from .metrics import ndcg_at_k, recall_at_k


# [ * ] "запросы" для proxy: уник. пары (user, anchor) из просмотров в окне (t0-6ч, t0]
def make_proxy_requests(con, cat, p, n_sample: int = 60000, seed: int = 42) -> pd.DataFrame:
    # это "прошлое" (д.-е до момента отсечения) - то, на основе чего модель делает прогноз
    reqs = data.load_view_requests(con, p.cutoff_us - p.request_window_us, p.cutoff_us)
    reqs = reqs.sample(n=min(n_sample, len(reqs)), random_state=seed).reset_index(drop=True)
    reqs = reqs.rename(columns={"item_id": "anchor_item_id"}).assign(
        anchor_code=lambda d: cat.codes(d["anchor_item_id"].to_numpy()))

    reqs = reqs[reqs["anchor_code"] >= 0].reset_index(drop=True)     # якорь не из каталога -> пропускаем
    reqs["group"] = cat.group[reqs["anchor_code"].to_numpy()]
    reqs["request_id"] = np.arange(len(reqs))
    return reqs


# [ * ] R_q: первые сообщения продавцу в (t0, t0+24ч] - только допустимые item-ы
def make_proxy_labels(con, cat, reqs: pd.DataFrame, p) -> dict[int, list[int]]:
    # это "будущее" (после отсечения) - целевые метки (Ground Truth): что модель должна была предсказать
    contacts = data.load_contacts_between(con, p.cutoff_us, p.cutoff_us + p.horizon_us)
    contacts = contacts.assign(item_code=lambda d: cat.codes(d["item_id"].to_numpy()))
    contacts = contacts[contacts["item_code"] >= 0].reset_index(drop=True)
    contacts["group"] = cat.group[contacts["item_code"].to_numpy()]

    # кого уже писали продавцу строго до отсечения -> выкидываем (повторный контакт не считаем "успехом")
    cb = data.load_contacted_before(con, p.cutoff_us)
    cb = cb.assign(item_code=lambda d: cat.codes(d["item_id"].to_numpy()))
    cb = cb[cb["item_code"] >= 0]

    prior = set(zip(cb["user_id"].to_numpy(), cb["item_code"].to_numpy()))
    keep = np.fromiter(((int(u), int(c)) not in prior for u, c in
                        zip(contacts["user_id"].to_numpy(), contacts["item_code"].to_numpy())),
                       dtype=bool, count=len(contacts))
    contacts = contacts[keep]

    # join "запросы" с контактами по юзеру + оставляем только допустимые пары
    rq = reqs[["user_id", "request_id", "anchor_code", "group"]].rename(columns={"group": "g_r"})
    ct = contacts[["user_id", "item_code", "group"]].rename(columns={"group": "g_c"})
    mrg = rq.merge(ct, on="user_id", how="inner")
    mrg = mrg[(mrg["g_r"] == mrg["g_c"]) & (mrg["item_code"] != mrg["anchor_code"])]

    labels = mrg.groupby("request_id")["item_code"].apply(lambda s: sorted(set(int(x) for x in s)))
    return labels.to_dict()


def run_validation(n_sample: int = 60000):
    p = PROXY
    con = data.connect()
    pipe = pipeline.prepare_pipeline(con, p)

    cat = pipe["cat"]
    prep_ev = pipe["prep_ev"]
    m = pipe["m"]
    pop = pipe["pop"]
    pop_top = pipe["pop_top"]
    hist = pipe["hist"]
    user_index = prep_ev.users

    reqs = make_proxy_requests(con, cat, p, n_sample=n_sample)
    labels = make_proxy_labels(con, cat, reqs, p)
    reqs["user_code"] = user_index.get_indexer(reqs["user_id"].to_numpy()).astype(np.int32)

    print(f"proxy requests: {len(reqs)}, с непустым R_q: {len(labels)} "
          f"({len(labels)/len(reqs):.2%}), всего релевантных: {sum(len(v) for v in labels.values())}")

    cb_map = pipeline.build_cb_map(con, cat, p.cutoff_us, user_ids=reqs["user_id"])

    # оцениваем только запросы с непустым R_q - по пустым NDCG не определён
    sub = reqs[reqs["request_id"].isin(labels)].reset_index(drop=True)
    rel_lists = [labels[int(rid)] for rid in sub["request_id"]]

    # гоняем каждый канал по отдельности + итоговый бленд (чтобы видеть вклад каждого)
    variants = {
        "popularity only": replace(p, w_cov=0.0, w_user=0.0, w_rec=0.0, w_pop=1.0, w_fav=0.0),
        "user history only": replace(p, w_cov=0.0, w_user=1.0, w_rec=0.0, w_pop=0.0, w_fav=0.0),
        "co-visit only": replace(p, w_cov=1.0, w_user=0.0, w_rec=0.0, w_pop=0.0, w_fav=0.0),
        "BLEND (final)": p,
    }
    rows = []
    for name, pv in variants.items():
        ans = pipeline.predict_answers(sub, cat=cat, m=m, pop=pop, pop_top=pop_top, hist=hist,
                                       user_index=user_index, cb_map=cb_map, p=pv)
        n10 = ndcg_at_k(ans, rel_lists, 10)
        rec = recall_at_k(ans, rel_lists, 100)
        rows.append((name, n10, rec))
        print(f"{name:22s} NDCG@10={n10:.4f}  Recall@100={rec:.4f}")

    # кандидатная стадия (бонус задания): тот же бленд, но отдаём 100 кандидатов
    ans100 = pipeline.predict_answers(sub, cat=cat, m=m, pop=pop, pop_top=pop_top, hist=hist,
                                      user_index=user_index, cb_map=cb_map, p=replace(p, k=100))
    print(f"{'candidates@100':22s} Recall@100={recall_at_k(ans100, rel_lists, 100):.4f}")

    out = pd.DataFrame(rows, columns=["variant", "ndcg_at_10", "recall_at_100"])
    (PROJECT_ROOT / "output").mkdir(exist_ok=True)
    out.to_csv(PROJECT_ROOT / "output" / "validation.csv", index=False)
    return out


if __name__ == "__main__":
    run_validation()
