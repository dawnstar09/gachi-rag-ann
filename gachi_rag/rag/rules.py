"""교육 도메인 규칙 보정.

- 개인정보·안전 문제가 있는 사례는 점수 보정이 아니라 필터로 제외한다.
- 교육목표 핵심 개념이 다른 사례는 후보에서 제외한다.
- 나머지 규칙은 [-1, 1] 범위의 특징값으로 만들고, 가중치는 검증 데이터에서 조정한다.
- Reranker/RRF 점수와 규칙 점수는 척도가 달라 그대로 더하지 않는다:
  1차 점수는 후보 내 순위 백분위(0~1)로 바꾼 뒤 규칙 특징과 가중합한다.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .corpus import Doc
from .query import StructuredQuery

LEVEL_ORDER = {"초등": 0, "중등": 1, "고등": 2}


@dataclass
class RuleWeights:
    level: float = 0.3       # 학교급 불일치 감점
    goal: float = 0.4        # 교육목표 부분 불일치 감점
    access: float = 0.2      # 학습 접근 특성 적합
    adopt: float = 0.08      # 교사 채택·평가 이력 (제한적)
    outcome: float = 0.08    # 수행 성공 이력 (표본 수로 축소)

    def to_dict(self):
        return asdict(self)


def hard_filter(doc: Doc, q: StructuredQuery) -> str | None:
    """제외 사유를 돌려준다. None이면 통과."""
    flags = doc.meta.get("flags") or []
    if "pii" in flags:
        return "개인정보 포함"
    if "unsafe" in flags:
        return "안전 문제"
    if q.concepts and doc.concepts and q.concepts[0] not in doc.concepts:
        # 핵심 개념이 다르면 제외. 단 교육과정의 일반 교수법 문서는 핵심 개념이 목록 어딘가에 있으면 통과
        return f"핵심 개념 불일치({q.concepts[0]}≠{','.join(doc.concepts)})"
    return None


def features(doc: Doc, q: StructuredQuery) -> dict[str, float]:
    f: dict[str, float] = {}

    # 1) 학교급: 다르면 -1. 단 목표 수 범위가 비슷하면(수행수준이 맞으면) 절반만 감점
    if doc.school_level != q.school_level:
        gap = abs(LEVEL_ORDER.get(doc.school_level, 0) - LEVEL_ORDER.get(q.school_level, 0))
        close = (doc.meta.get("goal_range") and q.goal_range
                 and abs(int(doc.meta["goal_range"]) - int(q.goal_range)) <= 2)
        f["level"] = -min(1.0, 0.6 * gap) * (0.5 if close else 1.0)
    else:
        f["level"] = 0.0

    # 2) 목표 개념: 질의 개념 중 문서가 다루는 비율이 낮으면 감점
    if q.concepts:
        overlap = len(set(q.concepts) & set(doc.concepts)) / len(set(q.concepts))
        f["goal"] = overlap - 1.0  # [-1, 0]
        if doc.meta.get("goal_range") and q.goal_range:
            diff = abs(int(doc.meta["goal_range"]) - int(q.goal_range))
            f["goal"] -= min(0.5, diff / 20)
    else:
        f["goal"] = 0.0

    # 3) 학습 접근 특성 적합도 [-1, 1]
    qa, da = set(q.access_tags), set(doc.access_tags)
    if qa:
        hit = len(qa & da) / len(qa)
        miss = 0.0
        if doc.meta.get("mode") == "text" and "text" not in qa:
            miss = 0.5  # 글 중심 활동인데 학생은 글 읽기가 어려움
        if "low_stimulus" in qa and "low_stimulus" not in da and doc.source_type == "case":
            miss += 0.1
        f["access"] = max(-1.0, min(1.0, 2 * hit - 1 - miss))
    else:
        f["access"] = 0.0

    # 4) 교사 채택 이력: 평가 점수가 있어야만, 채택 횟수는 상한을 둔다
    adopted = doc.meta.get("teacher_adopted") or 0
    rating = doc.meta.get("teacher_rating")
    if adopted and rating is not None:
        f["adopt"] = min(adopted, 5) / 5 * max(-1.0, min(1.0, (float(rating) - 3.0) / 2.0))
    else:
        f["adopt"] = 0.0

    # 5) 수행 성공 이력: 베타(1,1) 사전분포로 축소, 표본 신뢰도 n/(n+3), 비슷한 학생일 때만
    oc = doc.meta.get("outcome") or {}
    n, s = int(oc.get("n") or 0), int(oc.get("success") or 0)
    similar = f["level"] == 0.0 and f["access"] > 0
    if n and similar:
        rate = (s + 1) / (n + 2)
        f["outcome"] = (rate - 0.5) * 2 * (n / (n + 3))
    else:
        f["outcome"] = 0.0
    return f


def rescore(cands: list[tuple[Doc, float]], q: StructuredQuery, w: RuleWeights,
            ) -> tuple[list[tuple[Doc, float, dict[str, Any]]], list[dict[str, Any]]]:
    """cands: 1차 점수 내림차순 (doc, score). 반환: (재정렬 결과, 제외 목록)"""
    kept, dropped = [], []
    N = len(cands)
    for rank, (doc, base) in enumerate(cands):
        reason = hard_filter(doc, q)
        if reason:
            dropped.append({"doc_id": doc.id, "reason": reason})
            continue
        base_pct = 1.0 - rank / max(N - 1, 1)  # 순위 백분위: 척도 무관
        f = features(doc, q)
        final = base_pct + sum(getattr(w, k) * v for k, v in f.items())
        kept.append((doc, final, {"base_pct": round(base_pct, 3), **{k: round(v, 3) for k, v in f.items()}}))
    kept.sort(key=lambda x: -x[1])
    return kept, dropped


def explain(feat: dict[str, Any]) -> str:
    parts = []
    if feat.get("goal", 0) == 0:
        parts.append("목표 개념 일치")
    if feat.get("access", 0) > 0.3:
        parts.append("학습 접근 특성 맞음")
    if feat.get("level", 0) < 0:
        parts.append("학교급 다름(감점)")
    if feat.get("adopt", 0) > 0.2:
        parts.append("교사 평가 좋음")
    if feat.get("outcome", 0) > 0.2:
        parts.append("비슷한 학생 성공 기록")
    return ", ".join(parts)
