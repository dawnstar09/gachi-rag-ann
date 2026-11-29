"""검색 평가 지표. rel ≥ 2 를 '적합'으로 본다(Recall/MRR/Precision). nDCG는 등급(0~3)을 그대로 쓴다."""
from __future__ import annotations

import math

REL_THRESHOLD = 2


def recall_at(ranked: list[str], qrel: dict[str, int], k: int) -> float:
    rel = {d for d, r in qrel.items() if r >= REL_THRESHOLD}
    if not rel:
        return float("nan")
    return len(rel & set(ranked[:k])) / len(rel)


def precision_at(ranked: list[str], qrel: dict[str, int], k: int) -> float:
    top = ranked[:k]
    if not top:
        return 0.0
    return sum(1 for d in top if qrel.get(d, 0) >= REL_THRESHOLD) / k


def mrr_at(ranked: list[str], qrel: dict[str, int], k: int = 10) -> float:
    for i, d in enumerate(ranked[:k]):
        if qrel.get(d, 0) >= REL_THRESHOLD:
            return 1.0 / (i + 1)
    return 0.0


def ndcg_at(ranked: list[str], qrel: dict[str, int], k: int) -> float:
    def dcg(gains):
        return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains))

    gains = [qrel.get(d, 0) for d in ranked[:k]]
    ideal = sorted(qrel.values(), reverse=True)[:k]
    idcg = dcg(ideal)
    return dcg(gains) / idcg if idcg > 0 else float("nan")


def summarize(per_query: list[dict[str, float]]) -> dict[str, float]:
    keys = per_query[0].keys() if per_query else []
    out = {}
    for k in keys:
        vals = [q[k] for q in per_query if not (isinstance(q[k], float) and math.isnan(q[k]))]
        out[k] = round(sum(vals) / len(vals), 4) if vals else float("nan")
    return out
