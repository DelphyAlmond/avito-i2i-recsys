# метрики: NDCG@k и Recall@k (релевантность бинарная: item в R_q -> 1)
from __future__ import annotations

import numpy as np


# [ * ] NDCG@k: rel_{q,i} = 1, если item на позиции i входит в R_q; пустые позиции дают 0
def ndcg_at_k(rec_lists, rel_lists, k: int = 10) -> float:
    values = []
    for rec, rel in zip(rec_lists, rel_lists):
        rel = set(int(x) for x in rel)

        # DCG - сумма 1/log2(позиция+1) по попаданиям (i с нуля -> log2(i+2))
        dcg = sum(1.0 / np.log2(i + 2) for i, it in enumerate(rec[:k]) if int(it) in rel)
        # IDCG - максимум, который можно было собрать: все |R| релевантных на первых местах
        ideal = sum(1.0 / np.log2(i + 2) for i in range(min(k, len(rel))))
        values.append(dcg / ideal if ideal > 0 else 0.0)
    return float(np.mean(values))


# [ * ] Recall@k: доля релевантных, попавших в первые k
def recall_at_k(rec_lists, rel_lists, k: int = 100) -> float:
    return float(np.mean([
        len(set(int(x) for x in rec[:k]) & set(int(x) for x in rel)) / len(rel) if len(rel) else 0.0
        for rec, rel in zip(rec_lists, rel_lists)
    ]))
