"""검색 평가용 합성 데이터셋 생성.

!! 합성 데이터다. 실제 특수교사가 평가한 적합도가 아니다. !!
- 질의: 가상의 학생 프로필 60개 (목표 문장은 표현을 다양하게 바꿔 개념 추출이 쉽지 않게 함)
- 정답(qrels): 문서 메타데이터 기준 등급(0~3)
  case:       핵심 개념 일치(1) + 같은 학교급(+1) + 접근 특성 겹침≥50% & 목표 수 범위 ±3(+1), 개인정보·안전 플래그는 0
  curriculum: 핵심 개념 포함(1) + 같은 학교급(+1) + 그 개념이 문서의 주제(+1)
- 한계: 규칙 보정(F)이 같은 메타데이터를 쓰므로 합성 정답에서는 F가 유리하게 나온다(순환성).
  실제 성능 판단은 make_pool.py 로 뽑은 후보를 특수교사가 평가한 정답으로 다시 돌려야 한다.

실행: python3 -I backend/eval/build_dataset.py
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from app.rag.corpus import load_corpus  # noqa: E402

OUT = HERE / "data"
rng = random.Random(7)

GOALS = {
    "count": ["구체물을 {n}까지 하나씩 짚으며 셀 수 있다.", "{n}개 이하의 물건이 몇 개인지 말할 수 있다.",
              "그림 속 물건 {n}개를 세고 수를 고를 수 있다."],
    "numeral": ["1~{n} 숫자카드를 같은 수량과 짝지을 수 있다.", "{n}까지의 숫자를 읽을 수 있다."],
    "add": ["합이 {n} 이하인 덧셈을 그림으로 해결할 수 있다.", "두 묶음을 모아 모두 몇 개인지 알 수 있다(합 {n} 이하).",
            "{n} 이하 범위에서 더하기 상황을 식으로 나타낼 수 있다."],
    "sub": ["구체물을 덜어 내며 {n} 이하의 뺄셈을 할 수 있다.", "{n}개 중 몇 개를 먹으면 남은 개수를 알 수 있다.",
            "{n} 이하의 뺄셈을 그림과 식으로 해결할 수 있다."],
    "classify": ["색깔이나 종류 한 가지 기준으로 물건을 두 묶음으로 나눌 수 있다.", "같은 것끼리 바구니에 나누어 담을 수 있다.",
                 "물건을 종류대로 정리할 수 있다."],
    "sequence": ["세 장면 그림을 일의 순서대로 놓을 수 있다.", "아침 준비 과정을 차례대로 나열할 수 있다."],
    "compare": ["두 묶음 중 더 많은 쪽을 고를 수 있다.", "짝짓기로 많고 적음을 비교할 수 있다."],
    "shape": ["동그라미, 세모, 네모 모양을 구별할 수 있다.", "같은 모양끼리 모을 수 있다."],
    "money": ["10원짜리 동전 {n}개를 세어 낼 수 있다.", "가게 놀이에서 물건 값만큼 동전을 낼 수 있다."],
}
ACCESS_NOTES = {
    "concrete": "구체물을 직접 만질 때 집중을 잘 한다.",
    "visual": "그림 카드로 제시하면 반응이 좋다.",
    "text": "짧은 문장을 읽고 따라 할 수 있다.",
    "verbal_low": "말로 대답하기 어려워 그림 카드로 대답한다.",
    "low_stimulus": "큰 소리와 화면 움직임에 놀란다.",
    "photo": "실제 사진을 더 잘 알아본다.",
}


def make_profile(i: int) -> dict:
    concept = rng.choice(list(GOALS))
    n = rng.choice([3, 5, 5, 7, 10, 10, 20])
    goal = rng.choice(GOALS[concept]).format(n=n)
    level = rng.choices(["초등", "중등"], weights=[5, 1])[0]
    pres = rng.choice(["picture", "picture", "photo", "text"])
    concrete = rng.random() < 0.6
    low = rng.random() < 0.25
    verbal = rng.random() < 0.25
    tags = {"picture": {"visual"}, "photo": {"photo", "visual"}, "text": {"text"}}[pres]
    if concrete:
        tags.add("concrete")
    if low:
        tags.add("low_stimulus")
    if verbal:
        tags.add("verbal_low")
    cm = max(2, n - rng.choice([1, 2, 3]))
    student = {
        "id": f"q{i:03d}", "alias": f"평가 {i}", "school_level": level, "grade": rng.randint(1, 6 if level == "초등" else 3),
        "support_need": rng.choice(["high", "mid", "low"]),
        "performance": {"count_max": cm, "add_max": cm if concept == "sub" else 0, "sub_max": 0,
                        "numeral_read_max": cm, "classify": concept != "classify", "sequence_len": 2,
                        "reading": "word" if pres == "text" else "picture",
                        "notes": f"{cm}까지 셀 수 있다." + (" 숫자식 이해가 어렵다." if concept in ("add", "sub") else "")},
        "access": {"presentation": pres, "choices": rng.choice([2, 3, 4]), "concrete_objects": concrete,
                   "low_stimulus": low, "independent_minutes": rng.choice([3, 5, 8]),
                   "notes": " ".join(ACCESS_NOTES[t] for t in sorted(tags) if t in ACCESS_NOTES and rng.random() < 0.8)},
        "iep": {"subject": "수학", "long_goal": goal, "short_goals": [goal]},
    }
    truth = {"concept": concept, "school_level": level, "access_tags": sorted(tags), "goal_range": n}
    return {"student": student, "truth": truth}


def grade_case(doc, t) -> int:
    if doc.meta.get("flags"):
        return 0
    if t["concept"] not in doc.concepts:
        return 0
    rel = 1
    if doc.school_level == t["school_level"]:
        rel += 1
    acc = len(set(t["access_tags"]) & set(doc.access_tags)) / max(1, len(t["access_tags"]))
    text_mismatch = doc.meta.get("mode") == "text" and "text" not in t["access_tags"]
    gr = doc.meta.get("goal_range")
    if acc >= 0.5 and not text_mismatch and (gr is None or abs(gr - t["goal_range"]) <= 3):
        rel += 1
    return rel


def grade_cur(doc, t) -> int:
    if t["concept"] not in doc.concepts:
        return 0
    rel = 1
    if doc.school_level == t["school_level"]:
        rel += 1
    if doc.concepts[0] == t["concept"]:
        rel += 1
    return rel


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    corpus = load_corpus()
    qs = [make_profile(i) for i in range(1, 61)]
    with (OUT / "queries.jsonl").open("w", encoding="utf-8") as f:
        for q in qs:
            q["split"] = "dev" if int(q["student"]["id"][1:]) % 2 == 0 else "test"
            q["synthetic"] = True
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
    with (OUT / "qrels.jsonl").open("w", encoding="utf-8") as f:
        for q in qs:
            for col, grader in (("case", grade_case), ("curriculum", grade_cur)):
                for d in corpus[col]:
                    r = grader(d, q["truth"])
                    if r:
                        f.write(json.dumps({"qid": q["student"]["id"], "collection": col, "doc_id": d.id,
                                            "rel": r, "source": "synthetic-metadata"}, ensure_ascii=False) + "\n")
    print(f"{len(qs)} queries -> {OUT}")


if __name__ == "__main__":
    main()
