"""학생 프로필 → 구조화된 검색 질의 → (LLM) 다중 검색문 재작성.

자유서술 프로필을 그대로 벡터 검색에 넣지 않는다.
LLM 재작성 결과는 원본 프로필에 없는 장애 특성·수행수준을 추가했는지 검증하고, 실패하면 템플릿 검색문을 쓴다.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from .. import llm
from .text import CONCEPT_LABEL, extract_concepts, first_number

ACCESS_TAG_TEXT = {
    "concrete": "구체물 조작", "visual": "그림 자료", "photo": "실사 사진", "text": "글 읽기",
    "verbal_low": "말 대신 그림 카드 응답", "low_stimulus": "감각 자극 최소화",
}
SUPPORT_TEXT = {"high": "교사 지원 많이 필요", "mid": "교사 지원 부분적으로 필요", "low": "독립 수행 가능"}

# LLM이 프로필에 없는데 지어내면 안 되는 표현들 (장애 유형·특성·수준)
GUARDED_TERMS = {
    "자폐": ["자폐"], "ADHD": ["adhd", "주의력결핍", "과잉행동"], "청각": ["청각장애", "농"],
    "시각장애": ["시각장애", "저시력"], "지체": ["지체장애", "뇌병변"], "중도": ["중도", "중복장애"],
    "언어장애": ["언어장애", "무발화"], "경도": ["경도"], "감각민감": ["감각", "소리에 민감", "자극"],
}


@dataclass
class StructuredQuery:
    goal: str
    concepts: list[str]
    school_level: str = "초등"
    grade: Optional[int] = None
    level_text: str = ""
    access_tags: list[str] = field(default_factory=list)
    support_need: str = "mid"
    goal_range: Optional[int] = None
    subject: str = "수학"
    raw_text: str = ""            # 기존 방식(자유서술 전체)과 비교하기 위한 원문
    source_text: str = ""         # 검증용: 프로필 원문 전부

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def access_tags_from(access: dict[str, Any], performance: dict[str, Any] | None = None) -> list[str]:
    tags = set()
    pres = access.get("presentation", "picture")
    if pres == "picture":
        tags.add("visual")
    elif pres == "photo":
        tags.update({"photo", "visual"})
    elif pres == "text":
        tags.add("text")
    if access.get("concrete_objects"):
        tags.add("concrete")
    if access.get("low_stimulus"):
        tags.add("low_stimulus")
    notes = (access.get("notes") or "") + " " + ((performance or {}).get("notes") or "")
    if re.search(r"말로\s*(대답|표현|응답)하기\s*어렵|그림 카드로 (대답|응답|의사)|그림 카드를 가리켜", notes):
        tags.add("verbal_low")
    return sorted(tags)


def level_text_from(perf: dict[str, Any], concept: str | None) -> str:
    parts = []
    cm = perf.get("count_max", 0)
    if cm:
        parts.append(f"{cm}까지 셀 수 있음")
    if concept in ("add", "sub"):
        if perf.get("add_max"):
            parts.append(f"합 {perf['add_max']} 이하 덧셈 가능")
        else:
            parts.append("덧셈 아직 어려움")
        if perf.get("sub_max"):
            parts.append(f"{perf['sub_max']} 이하 뺄셈 가능")
        elif concept == "sub":
            parts.append("뺄셈 식 이해 어려움")
    if concept == "classify":
        parts.append("한 가지 기준 분류 가능" if perf.get("classify") else "분류 어려움")
    if concept == "sequence":
        parts.append(f"{perf.get('sequence_len', 0)}단계 순서 가능")
    if perf.get("notes"):
        parts.append(perf["notes"])
    return ", ".join(parts)


def from_student(student: dict[str, Any], goal: Optional[str] = None) -> StructuredQuery:
    iep = student.get("iep", {})
    goal = goal or (iep.get("short_goals") or [iep.get("long_goal", "")])[0]
    concepts = extract_concepts(goal) or extract_concepts(iep.get("long_goal", ""))
    perf = student.get("performance", {})
    access = student.get("access", {})
    raw = " ".join([
        iep.get("long_goal", ""), " ".join(iep.get("short_goals", [])),
        perf.get("notes", ""), access.get("notes", ""),
    ] + list(student.get("_notes") or []))
    return StructuredQuery(
        goal=goal, concepts=concepts, school_level=student.get("school_level", "초등"),
        grade=student.get("grade"), level_text=level_text_from(perf, concepts[0] if concepts else None),
        access_tags=access_tags_from(access, perf), support_need=student.get("support_need", "mid"),
        goal_range=first_number(goal), subject=iep.get("subject", "수학"), raw_text=raw.strip(),
        source_text=raw,
    )


def template_queries(q: StructuredQuery) -> list[str]:
    """LLM 없이 만드는 목적별 검색문 3개 (자료 찾기 / 사례 찾기 / 전략 찾기)."""
    concept = CONCEPT_LABEL.get(q.concepts[0], "") if q.concepts else ""
    access = " ".join(ACCESS_TAG_TEXT[t] for t in q.access_tags if t in ACCESS_TAG_TEXT)
    level = q.level_text.split(",")[0] if q.level_text else ""
    return [
        f"{access} 활용 {q.goal} 교수학습 활동".strip(),
        f"{level} 학생의 {concept} {access} 연계 지도 사례".strip(),
        f"{q.school_level} 지적장애 학생 {concept} 단계별 교수전략 {SUPPORT_TEXT.get(q.support_need, '')}".strip(),
    ]


REWRITE_SYSTEM = (
    "너는 특수교육 자료 검색을 돕는다. 주어진 학생 정보만 사용해서 목적이 다른 한국어 검색문 3개를 만든다. "
    "1) 교수학습 활동 자료 찾기 2) 비슷한 학생의 지도 사례 찾기 3) 단계별 교수전략 찾기. "
    "입력에 없는 장애 유형, 특성, 수행수준, 학년을 절대 추가하지 마라. 각 검색문은 40자 이내. "
    'JSON {"queries": ["...", "...", "..."]} 로만 답하라.'
)


def _guard_violations(query: str, source: str) -> list[str]:
    bad = []
    s = source.lower()
    for label, terms in GUARDED_TERMS.items():
        for t in terms:
            if t in query.lower() and t not in s:
                bad.append(label)
    # 원본에 없는 숫자(수 범위) 추가 금지
    src_nums = set(re.findall(r"\d+", source))
    for n in re.findall(r"\d+", query):
        if n not in src_nums:
            bad.append(f"숫자 {n}")
    return bad


def llm_queries(q: StructuredQuery) -> tuple[list[str], dict[str, Any]]:
    """LLM 재작성. (검색문, 진단정보) 반환. 실패·검증 탈락 시 템플릿으로 대체."""
    info: dict[str, Any] = {"method": "template", "rejected": []}
    source = " ".join([q.goal, q.level_text, q.school_level, str(q.grade or ""), q.source_text,
                       " ".join(ACCESS_TAG_TEXT.get(t, "") for t in q.access_tags),
                       SUPPORT_TEXT.get(q.support_need, ""), "지적장애"])
    user = (
        f"학교급·교과: {q.school_level} {q.subject}\n교육목표: {q.goal}\n현재 학습수행수준: {q.level_text}\n"
        f"학습 접근 특성: {', '.join(ACCESS_TAG_TEXT.get(t, t) for t in q.access_tags)}\n"
        f"교사 지원 필요도: {SUPPORT_TEXT.get(q.support_need, '')}"
    )
    out = llm.chat_json(REWRITE_SYSTEM, user, temperature=0.2)
    if not out or not isinstance(out.get("queries"), list):
        return template_queries(q), info
    good = []
    for cand in out["queries"][:3]:
        if not isinstance(cand, str) or not cand.strip():
            continue
        bad = _guard_violations(cand, source)
        if bad:
            info["rejected"].append({"query": cand, "reason": bad})
        else:
            good.append(cand.strip())
    if len(good) < 2:  # 절반 이상 탈락하면 신뢰하지 않음
        return template_queries(q), info
    info["method"] = "llm"
    return good, info
