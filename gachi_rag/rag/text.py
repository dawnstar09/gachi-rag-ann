"""한국어 텍스트 처리 유틸: 토큰화(BM25용), 교육 개념 추출."""
from __future__ import annotations

import re

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
# 흔한 조사·어미 (단순 접미 제거용, 형태소 분석기 없이 동작)
_JOSA = ("으로", "에서", "에게", "까지", "부터", "하고", "이나", "처럼", "보다", "를", "을", "이", "가", "은",
         "는", "에", "의", "와", "과", "도", "로", "만")

CONCEPT_KEYWORDS: dict[str, list[str]] = {
    "count": ["세기", "세어", "세고", "셀 수", "수량", "몇 개", "수 세"],
    "numeral": ["숫자", "수 읽", "숫자카드", "읽기"],
    "add": ["덧셈", "더하기", "모으기", "모아", "합이", "합 ", "모두 몇"],
    "sub": ["뺄셈", "빼기", "덜어", "가르기", "남은", "먹었", "날아갔"],
    "classify": ["분류", "나누어 담", "두 묶음으로", "같은 것끼리", "바구니에 나누", "기준으로"],
    "sequence": ["순서", "차례", "먼저", "다음에"],
    "compare": ["비교", "많고 적", "더 많", "더 적", "더 큰"],
    "shape": ["모양", "도형", "동그라미", "세모", "네모"],
    "money": ["동전", "화폐", "돈", "가게", "물건 값"],
    "time": ["시각", "시계", "몇 시"],
    "measure": ["길이", "무게", "들이"],
    "pattern": ["규칙", "반복"],
    # 기본 교육과정 수학 성취기준(별책 3)에 맞춰 추가한 활동 종류
    "placevalue": ["몇십", "몇백", "몇천", "두 자리", "세 자리", "네 자리", "자릿값", "묶음과 낱개"],
    "calendar": ["요일", "며칠", "달력", "몇 월"],
    "mul": ["곱셈", "구구", "몇 배", "묶어 세"],
    "div": ["나눗셈", "몫", "똑같이 나누"],
    "graph": ["그래프", "표로"],
    "position": ["위치", "방향", "앞, 뒤", "위, 아래"],
    "schedule": ["계획표"],
}

CONCEPT_LABEL = {
    "count": "수 세기", "numeral": "숫자 읽기", "add": "덧셈", "sub": "뺄셈", "classify": "분류하기",
    "sequence": "순서 알기", "compare": "비교하기", "shape": "모양 알기", "money": "화폐", "time": "시각",
    "measure": "측정", "pattern": "규칙 찾기",
    "placevalue": "자릿값", "calendar": "달력", "mul": "곱셈", "div": "나눗셈", "graph": "그래프", "position": "위치",
    "schedule": "계획표", "std": "성취기준 활동", "zero": "0 알기",
}


def extract_concepts(text: str) -> list[str]:
    """목표 문장에서 교육 개념을 뽑는다. 앞에 나온 개념이 핵심 개념(첫 번째)."""
    found: list[tuple[int, str]] = []
    for concept, kws in CONCEPT_KEYWORDS.items():
        pos = [text.find(k) for k in kws if k in text]
        if pos:
            found.append((min(pos), concept))
    found.sort()
    concepts = [c for _, c in found]
    # "덧셈과 뺄셈" 처럼 연산이 명시되면 '세기'는 부차 개념
    if ("add" in concepts or "sub" in concepts) and concepts and concepts[0] == "count":
        concepts.append(concepts.pop(0))
    return concepts


def first_number(text: str) -> int | None:
    m = re.search(r"(\d+)", text)
    return int(m.group(1)) if m else None


def tokenize(text: str) -> list[str]:
    """공백 토큰 + 조사 제거 토큰 + 음절 bigram. 형태소 분석기 없이 한국어 BM25를 쓰기 위한 근사."""
    text = _PUNCT.sub(" ", text.lower())
    out: list[str] = []
    for tok in text.split():
        out.append(tok)
        stem = tok
        for j in _JOSA:
            if len(stem) > len(j) + 1 and stem.endswith(j):
                stem = stem[: -len(j)]
                break
        if stem != tok:
            out.append(stem)
        if len(stem) >= 2:
            out.extend(stem[i:i + 2] for i in range(len(stem) - 1))
    return out
