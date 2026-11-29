"""1단계: 검색 후보 기록 수집 → data/raw_rerank_logs.csv

같이학습 서비스의 검색 파이프라인(LSA + BM25 → RRF)을 가상 학생 60명 × 문서 묶음 2개에 그대로 돌려서,
학생마다 뽑힌 후보 문서 40개를 한 줄씩 기록한다. 한 줄 = (학생, 후보 문서) 한 쌍.

각 줄에 남기는 것
- 1차 검색 신호: LSA 코사인 유사도, BM25 점수, 각 검색 목록에서의 순위, RRF 점수·순위
- 규칙 신호: 서비스 규칙 보정(rules.py)이 쓰는 특징 5개 + 필터 제외 여부
- 문서·학생 정보: 문서 종류, 길이, 학교급 일치, 접근 특성 개수 등
- 정답(rel): 0~3 적합 등급 (data/eval/qrels.jsonl, 합성 정답)

실행: python 01_collect_features.py
"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from gachi_rag.rag.pipeline import Retriever, RetrieverConfig  # noqa: E402
from gachi_rag.rag.query import from_student, template_queries  # noqa: E402
from gachi_rag.rag.rules import features as rule_features, hard_filter  # noqa: E402
from gachi_rag.rag.text import tokenize  # noqa: E402
from gachi_rag.rag.index import rrf  # noqa: E402

K = 40          # 서비스와 같은 후보 수 (best_config.json: k_candidates=40)
RRF_K = 60      # RRF 상수 (Cormack 외 2009 기본값, 서비스와 동일)
# 서비스 구성(best_config.json): 사례 검색은 틀 다듬기, 교육과정 검색은 원문 그대로
REWRITE = {"case": "template", "curriculum": None}


def load_eval():
    qs = [json.loads(l) for l in (ROOT / "data/eval/queries.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    qrels: dict[tuple[str, str], dict[str, int]] = {}
    for l in (ROOT / "data/eval/qrels.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            qrels.setdefault((r["qid"], r["collection"]), {})[r["doc_id"]] = int(r["rel"])
    return qs, qrels


def bm25_all(bm, query: str) -> np.ndarray:
    """BM25 점수를 문서 전체에 대해 계산(검색 상위에 없던 문서는 0)."""
    s = np.zeros(len(bm.docs), dtype="float64")
    for i, v in bm.search(query, len(bm.docs)):
        s[i] = v
    return s


def main() -> None:
    qs, qrels = load_eval()
    r = Retriever()
    rows = []
    for col in ("case", "curriculum"):
        ci = r.cols[col]
        emb, dindex = ci.dense_for("lsa", r.models)
        bm = ci.bm25_index()
        for q in qs:
            sq = from_student(q["student"])
            queries = template_queries(sq) if REWRITE[col] == "template" else [sq.raw_text or sq.goal]

            # 1차 검색: 검색문마다 LSA 목록 1개 + BM25 목록 1개 → RRF (pipeline.search 와 같은 순서)
            qv = emb.encode_queries(queries)
            cos = qv @ dindex.vectors.T                     # (검색문 수, 문서 수)
            bms = np.stack([bm25_all(bm, s) for s in queries])
            lists = []
            for j in range(len(queries)):
                lists.append([i for i, _ in dindex.search(qv[j], K)])
            for s in queries:
                lists.append([i for i, _ in bm.search(s, K)])
            fused = rrf(lists, RRF_K)[:K]
            n_lsa = len(queries)

            qrel = qrels.get((sq_id := q["student"]["id"], col), {})
            for rank, (i, rrf_score) in enumerate(fused):
                d = ci.docs[i]
                f = rule_features(d, sq)
                reason = hard_filter(d, sq) or ""
                lsa_ranks = [lst.index(i) if i in lst else K for lst in lists[:n_lsa]]
                bm_ranks = [lst.index(i) if i in lst else K for lst in lists[n_lsa:]]
                q_tok = set(tokenize(" ".join(queries)))
                d_tok = set(tokenize(d.full_text))
                rows.append({
                    "qid": sq_id, "split": q["split"], "collection": col, "doc_id": d.id,
                    "doc_type": d.source_type if col == "case" else ("chongron" if d.meta.get("official") else "guide"),
                    # 1차 검색 신호
                    "rrf_rank": rank, "rrf_score": rrf_score,
                    "lsa_cos_max": float(cos[:, i].max()), "lsa_cos_mean": float(cos[:, i].mean()),
                    "lsa_rank_best": min(lsa_ranks), "bm25_max": float(bms[:, i].max()),
                    "bm25_rank_best": min(bm_ranks) if bm_ranks else K,
                    "n_lists_hit": sum(1 for lst in lists if i in lst), "n_lists": len(lists),
                    "token_overlap": len(q_tok & d_tok) / max(1, len(q_tok)),
                    # 규칙 신호 (rules.py 그대로)
                    "rule_level": f["level"], "rule_goal": f["goal"], "rule_access": f["access"],
                    "rule_adopt": f["adopt"], "rule_outcome": f["outcome"],
                    "filtered": int(bool(reason)), "filter_reason": reason.split("(")[0] if reason else "",
                    # 문서·학생 정보
                    "doc_len": len(d.full_text), "doc_n_concepts": len(d.concepts),
                    "doc_n_access": len(d.access_tags),
                    "same_level": int(d.school_level == sq.school_level),
                    "q_n_access": len(sq.access_tags), "q_has_concept": int(bool(sq.concepts)),
                    "q_goal_range": sq.goal_range if sq.goal_range is not None else "",
                    "doc_goal_range": d.meta.get("goal_range") if d.meta.get("goal_range") is not None else "",
                    # 정답
                    "rel": qrel.get(d.id, 0),
                    "n_rel_total": sum(1 for v in qrel.values() if v >= 2),
                })
    out = ROOT / "data/raw_rerank_logs.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)}행 → {out}")


if __name__ == "__main__":
    main()
