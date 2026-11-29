"""6단계: 시연용 웹 페이지 만들기 → index.html (파일 하나, 인터넷 없이 열림)

시험용 학생 30명의 검색 후보와 학습된 ANN 가중치(results/ann_model.json)를 페이지 안에 넣는다.
ANN 점수는 페이지가 브라우저에서 직접 계산한다(표준화 → 64 → 32 → 점수). 서버 없이도 모델이 돈다는 걸 보여 주려는 것.

실행: python 06_build_demo.py
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np

from common import FEATURES, ROOT, f_scores, load, per_group_ndcg

sys.path.insert(0, str(ROOT))
from gachi_rag.rag.corpus import load_corpus  # noqa: E402
from rank_ann import RankANN  # noqa: E402


def idcg10(qrel: dict) -> float:
    ideal = sorted(qrel.values(), reverse=True)[:10]
    return sum((2 ** g - 1) / math.log2(i + 2) for i, g in enumerate(ideal))


def main() -> None:
    df, qrels = load()
    test = df[df.split == "test"].reset_index(drop=True)
    res = json.loads((ROOT / "results/test_results.json").read_text(encoding="utf-8"))
    model = json.loads((ROOT / "results/ann_model.json").read_text(encoding="utf-8"))
    titles = {d.id: d.title for col in load_corpus().values() for d in col}
    qs = {json.loads(l)["student"]["id"]: json.loads(l)["student"]
          for l in (ROOT / "data/eval/queries.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    test["f_score"] = f_scores(test, res["F_weights"])

    # 확인용: 파이썬으로 같은 가중치를 돌린 nDCG (페이지 계산이 이 값과 같아야 한다)
    m = RankANN(hidden=tuple(model["hidden"]), act=model["act"])
    m.W = [np.array(w) for w in model["W"]]
    m.b = [np.array(b) for b in model["b"]]
    X = (test[FEATURES].to_numpy(float) - np.array(model["mean"])) / np.array(model["std"])
    py_ndcg = per_group_ndcg(test, m.predict(X), qrels)

    students = []
    for qid, sub in test.groupby("qid", sort=True):
        st = qs[qid]
        groups = {}
        for col, g in sub.groupby("collection"):
            key = f"{qid}|{col}"
            groups[col] = {"idcg": idcg10(qrels.get(key, {})),
                           "py_ndcg": round(float(py_ndcg[key]), 4),
                           "docs": [{"t": titles[r.doc_id], "rel": int(r.rel), "rr": int(r.rrf_rank), "fl": int(r.filtered),
                                     "f": round(float(r.f_score), 4),
                                     "x": [round(float(getattr(r, f)), 5) for f in FEATURES]} for r in g.itertuples()]}
        students.append({"qid": qid, "goal": st["iep"]["long_goal"], "level": st["school_level"],
                         "perf": st["performance"]["notes"], "access": st["access"]["notes"], "groups": groups})
    data = {"model": {k: model[k] for k in ("features", "mean", "std", "W", "b", "hidden", "act")},
            "students": students, "table": res["test_table"], "ann_vs_f": res["ann_vs_f"]}
    html = (ROOT / "web/template.html").read_text(encoding="utf-8").replace(
        "/*__DATA__*/null", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    (ROOT / "index.html").write_text(html, encoding="utf-8")
    print(f"index.html {len(html)/1024:.0f}KB, 학생 {len(students)}명")


if __name__ == "__main__":
    main()
