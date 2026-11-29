"""학습·평가에 같이 쓰는 함수: 데이터 불러오기, nDCG 계산, 규칙 보정(F) 재현·조정, 학생 단위 교차검증."""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FEATURES = [
    "rrf_rank_pct", "rrf_score_qn", "lsa_cos_max", "lsa_cos_mean", "lsa_cos_qn", "lsa_rank_pct",
    "bm25_log", "bm25_qn", "bm25_rank_pct", "hit_ratio", "token_overlap",
    "rule_level", "rule_goal", "rule_access", "rule_adopt", "rule_outcome", "filtered",
    "same_level", "doc_len_log", "doc_n_concepts", "doc_n_access", "q_n_access", "q_has_concept",
    "range_pair", "range_diff_norm", "is_case", "dt_chongron", "dt_guide",
]
RULE_KEYS = ["level", "goal", "access", "adopt", "outcome"]
# 서비스 실험(run_experiments.py tune_weights)과 같은 격자: 3×2×3×2×2 = 72가지
F_GRID = {"level": [0.0, 0.3, 0.6], "goal": [0.2, 0.5], "access": [0.0, 0.2, 0.5], "adopt": [0.0, 0.1],
          "outcome": [0.0, 0.1]}


def load():
    df = pd.read_csv(ROOT / "iep_rag_preprocessed.csv")
    df["group"] = df["qid"] + "|" + df["collection"]
    qrels: dict[str, dict[str, int]] = {}
    for line in (ROOT / "data/eval/qrels.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            qrels.setdefault(f"{r['qid']}|{r['collection']}", {})[r["doc_id"]] = int(r["rel"])
    return df, qrels


def ndcg10(ranked: list[str], qrel: dict[str, int]) -> float:
    """eval/metrics.py 와 같은 식: 정답 등급 그대로, 이상적 순위는 후보 밖 정답까지 포함."""
    gains = [qrel.get(d, 0) for d in ranked[:10]]
    dcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(qrel.values(), reverse=True)[:10]
    idcg = sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else float("nan")


def per_group_ndcg(part: pd.DataFrame, score: np.ndarray, qrels, drop_filtered: bool = False) -> pd.Series:
    """그룹(학생×문서 묶음)마다 점수 내림차순으로 줄 세워 nDCG@10. 동점이면 기존 RRF 순위가 앞선 쪽."""
    p = part.assign(_s=score)
    if drop_filtered:
        p = p[p["filtered"] == 0]
    out = {}
    for g, sub in p.groupby("group", sort=False):
        ranked = sub.sort_values(["_s", "rrf_rank"], ascending=[False, True])["doc_id"].tolist()
        out[g] = ndcg10(ranked, qrels.get(g, {}))
    for g in part["group"].unique():  # 필터로 후보가 모두 빠진 그룹은 0점
        out.setdefault(g, 0.0)
    return pd.Series(out)


def f_scores(part: pd.DataFrame, weights: dict[str, dict[str, float]]) -> np.ndarray:
    """서비스 규칙 보정 rescore() 재현: 순위 백분위 + Σ 가중치 × 규칙 특징 (필터 문서는 평가 때 뺀다)."""
    s = part["rrf_rank_pct"].to_numpy(copy=True)
    for col, w in weights.items():
        m = (part["collection"] == col).to_numpy()
        for k in RULE_KEYS:
            s[m] += w[k] * part.loc[m, f"rule_{k}"].to_numpy()
    return s


def tune_f(part: pd.DataFrame, qrels) -> dict[str, dict[str, float]]:
    """주어진 학습 그룹에서 nDCG@10 평균이 가장 높은 규칙 가중치를 문서 묶음별로 격자 탐색."""
    best_all = {}
    for col in ("case", "curriculum"):
        sub = part[part["collection"] == col]
        if sub.empty:
            best_all[col] = {"level": 0.6, "goal": 0.5, "access": 0.5, "adopt": 0.1, "outcome": 0.1}
            continue
        best, best_w = -1.0, None
        for vals in itertools.product(*F_GRID.values()):
            w = dict(zip(F_GRID.keys(), vals))
            v = per_group_ndcg(sub, f_scores(sub, {col: w}), qrels, drop_filtered=True).mean()
            if v > best:
                best, best_w = v, w
        best_all[col] = best_w
    return best_all


class Scaler:
    """평균 0, 표준편차 1. 학습 데이터로만 맞춘다(시험 데이터 정보가 새지 않게)."""

    def fit(self, X):
        self.mu, self.sd = X.mean(0), X.std(0)
        self.sd[self.sd == 0] = 1.0
        return self

    def transform(self, X):
        return (X - self.mu) / self.sd


def group_folds(qids: list[str], k: int = 5, seed: int = 0):
    """학생 단위로 k겹 나누기. 한 학생의 사례·교육과정 후보는 같은 겹에 들어간다(정보 누출 방지)."""
    rng = np.random.default_rng(seed)
    q = np.array(sorted(qids))
    rng.shuffle(q)
    return [set(x) for x in np.array_split(q, k)]
