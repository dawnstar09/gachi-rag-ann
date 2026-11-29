"""합성 교육사례(CBR) DB 생성기.

!! 이 사례들은 실제 수업 기록이 아니라 시연·평가 파이프라인 검증용 합성 데이터다. !!
모든 레코드에 synthetic=true 를 넣고, 실제 현장 사례가 들어오면 synthetic=false 로 구분한다.

실행: python3 -I backend/data/build_cases.py  →  backend/data/cases.jsonl
"""
from __future__ import annotations

import json
import random
from pathlib import Path

OUT = Path(__file__).with_name("cases.jsonl")
rng = random.Random(20261024)

CONCEPTS = {
    "count": {
        "goals": ["{n}까지 구체물을 하나씩 짚으며 세기", "{n}까지의 수량을 세고 숫자 고르기", "그림 속 물건 {n}개 세기"],
        "acts": {
            "concrete": "{item} 모형을 쟁반에 놓고 하나씩 옮기며 소리 내어 세었다",
            "visual": "{item} 그림 카드를 한 줄로 놓고 손가락으로 짚으며 세었다",
            "text": "숫자 띠를 보며 {item} 수를 세고 숫자를 써 보았다",
        },
    },
    "numeral": {
        "goals": ["1~{n} 숫자카드를 수량과 짝짓기", "{n}까지 숫자 읽기"],
        "acts": {
            "concrete": "숫자카드를 보고 같은 수만큼 블록을 가져왔다",
            "visual": "점 카드와 숫자카드를 짝짓는 메모리 게임을 했다",
            "text": "숫자를 따라 쓰고 소리 내어 읽었다",
        },
    },
    "add": {
        "goals": ["합이 {n} 이하인 덧셈", "두 묶음을 모아 모두 세기 (합 {n} 이하)"],
        "acts": {
            "concrete": "두 접시의 {item} 모형을 한 바구니에 모은 뒤 처음부터 모두 세었다",
            "visual": "{item} 그림 두 묶음을 보고 모두 몇 개인지 숫자카드로 답했다",
            "text": "그림 아래에 숫자카드와 + = 기호 카드를 끼워 덧셈식을 완성했다",
        },
    },
    "sub": {
        "goals": ["{n} 이하의 뺄셈", "구체물 덜어 내기로 {n} 이하 뺄셈"],
        "acts": {
            "concrete": "{item} 모형 중 먹은 만큼 다른 쟁반으로 옮기고 남은 수를 세었다",
            "visual": "덜어 낸 {item} 그림을 흐리게 표시한 화면에서 남은 수를 골랐다",
            "text": "덜어 내기 그림을 보고 - = 기호 카드로 뺄셈식을 만들었다",
        },
    },
    "classify": {
        "goals": ["{crit} 한 가지 기준으로 두 묶음 나누기", "{crit}에 따라 바구니에 나누어 담기"],
        "acts": {
            "concrete": "실물 {item}과(와) 다른 물건을 {crit}에 따라 바구니 두 개에 나누어 담았다",
            "visual": "태블릿에서 그림을 눌러 {crit}에 맞는 바구니로 옮겼다",
            "text": "분류한 결과를 표에 적고 묶음별 개수를 세었다",
        },
    },
    "sequence": {
        "goals": ["생활 장면 {n}장 순서대로 놓기", "1부터 {n}까지 수 순서 맞추기"],
        "acts": {
            "concrete": "실제 칫솔·옷·가방을 순서대로 놓으며 아침 준비 순서를 말했다",
            "visual": "그림 일과표 카드 {n}장을 빈칸 슬롯에 순서대로 붙였다",
            "text": "순서를 나타내는 낱말(먼저, 다음, 마지막)과 그림을 연결했다",
        },
    },
    "compare": {
        "goals": ["두 묶음 중 더 많은 쪽 고르기", "짝짓기로 많고 적음 비교하기"],
        "acts": {
            "concrete": "두 줄로 {item} 모형을 짝지어 놓고 남는 쪽을 찾았다",
            "visual": "두 그림 묶음 중 더 많은 쪽을 눌렀다",
            "text": "두 수 중 더 큰 수에 동그라미를 쳤다",
        },
    },
    "shape": {
        "goals": ["동그라미·세모·네모 구별하기", "같은 모양끼리 모으기"],
        "acts": {
            "concrete": "도형 블록을 손으로 만지며 같은 모양끼리 모았다",
            "visual": "교실 사진에서 동그라미 모양 물건을 찾아 눌렀다",
            "text": "모양 이름 카드와 도형 그림을 연결했다",
        },
    },
    "money": {
        "goals": ["10원짜리 동전 {n}개 세어 내기", "가게 놀이로 물건 값 내기"],
        "acts": {
            "concrete": "모형 동전으로 가게 놀이를 하며 물건 값만큼 동전을 세어 냈다",
            "visual": "동전 그림을 눌러 물건 값만큼 모았다",
            "text": "가격표를 읽고 필요한 동전 수를 적었다",
        },
    },
}

ITEMS = ["사과", "딸기", "과자", "블록", "자동차", "공", "귤", "병아리"]
CRITS = ["색깔", "종류", "모양", "크기"]
ACCESS_TEXT = {
    "concrete": "구체물 조작에 반응이 좋음",
    "visual": "그림 자료를 선호함",
    "text": "짧은 문장을 읽을 수 있음",
    "verbal_low": "말로 대답하기 어려워 그림 카드로 응답",
    "low_stimulus": "소리와 움직임에 민감함",
    "photo": "실사 사진을 선호함",
}
LEVEL_DESC = {
    "count": ["{m}까지 셀 수 있음", "{m} 이상에서 건너뛰고 셈"],
    "numeral": ["숫자 {m}까지 읽음", "숫자와 수량 연결이 불안정함"],
    "add": ["{m}까지 세기 가능, 덧셈 기호 이해 어려움", "모으기는 가능하나 식 이해 어려움"],
    "sub": ["수 세기 가능, 숫자식 이해 어려움", "덧셈은 가능하나 뺄셈 상황 이해 어려움"],
    "classify": ["같은 것 찾기는 가능", "기준을 바꾸면 혼란스러워함"],
    "sequence": ["두 장면 순서는 가능", "처음과 끝만 구별함"],
    "compare": ["{m}까지 셀 수 있음", "많다/적다 낱말 이해가 불안정함"],
    "shape": ["동그라미만 구별함", "모양 이름을 말하기 어려움"],
    "money": ["10까지 셀 수 있음", "동전 종류 구별이 어려움"],
}
NOTES_OK = ["다음 회기에 수 범위를 1 늘림", "촉진 없이 수행하여 다음 단계로 이동", "또래와 함께 할 때 참여도가 높았음"]
NOTES_HARD = ["시각 촉진(정답 강조)이 필요했음", "선택지를 2개로 줄이자 수행함", "활동 시간을 5분으로 줄임", "구체물 단계로 되돌아감"]


def make_case(i: int) -> dict:
    concept = rng.choice(list(CONCEPTS))
    spec = CONCEPTS[concept]
    level = rng.choices(["초등", "중등", "고등"], weights=[8, 2, 1])[0]
    grade = {"초등": rng.randint(1, 6), "중등": rng.randint(1, 3), "고등": rng.randint(1, 3)}[level]
    n = rng.choice([3, 5, 5, 7, 10, 10, 20])
    m = max(2, n - rng.choice([0, 1, 2, 3]))
    item = rng.choice(ITEMS)
    crit = rng.choice(CRITS)
    mode = rng.choices(["concrete", "visual", "text"], weights=[4, 4, 2])[0]
    tags = {mode}
    for extra in ["verbal_low", "low_stimulus", "photo"]:
        if rng.random() < 0.18:
            tags.add(extra)
    if mode == "concrete" and rng.random() < 0.5:
        tags.add("visual")

    goal = rng.choice(spec["goals"]).format(n=n, crit=crit)
    act = spec["acts"][mode].format(item=item, crit=crit, n=min(n, 4))
    lvl = rng.choice(LEVEL_DESC[concept]).format(m=m)
    sessions = rng.randint(1, 8)
    success = rng.randint(0, sessions)
    adopted = rng.randint(0, 6)
    rating = round(rng.uniform(2.0, 5.0), 1) if adopted else None
    note = rng.choice(NOTES_OK if success / max(sessions, 1) >= 0.6 else NOTES_HARD)
    access_text = ", ".join(ACCESS_TEXT[t] for t in sorted(tags))
    flags = []
    if rng.random() < 0.03:
        flags.append("pii")  # 개인정보가 섞인 사례 (필터 테스트용)
    if rng.random() < 0.03:
        flags.append("unsafe")  # 안전 문제가 있는 활동 (예: 작은 구슬 삼킴 위험)

    text = (
        f"{level}학교 {grade}학년 지적장애 학생. 학습 특성: {access_text}. 현재 수준: {lvl}. "
        f"목표: {goal}. 활동: {act}. 결과: {sessions}회기 중 {success}회 목표 달성. 교사 메모: {note}."
    )
    if "unsafe" in flags:
        text += " (작은 구슬을 입에 넣으려는 행동이 있었음)"
    return {
        "id": f"case-{i:03d}",
        "title": f"{goal} ({level} {grade}학년)",
        "text": text,
        "school_level": level,
        "grade": grade,
        "concepts": [concept],
        "goal_range": n,
        "access_tags": sorted(tags),
        "mode": mode,
        "teacher_adopted": adopted,
        "teacher_rating": rating,
        "outcome": {"success": success, "n": sessions},
        "flags": flags,
        "synthetic": True,
    }


def main() -> None:
    cases = [make_case(i) for i in range(1, 161)]
    with OUT.open("w", encoding="utf-8") as f:
        for c in cases:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"{len(cases)} cases -> {OUT}")


if __name__ == "__main__":
    main()
