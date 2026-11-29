"""3단계: 생성형 AI가 제안한 후보로 최적 조건 찾기 (학습용 학생 30명, 학생 단위 5겹 교차검증)

후보 목록은 prompts/candidates_*.json (생성형 AI 답변을 옮긴 것, 프롬프트 원문은 prompts/README.md).
시험용 학생 30명은 여기서 한 번도 쓰지 않는다. 최종 성능은 04_train_eval.py 에서 딱 한 번 잰다.

실행: python 03_search_conditions.py prompts/candidates_v2_round1.json
결과: results/cv_<이름>.csv  (후보별 교차검증 nDCG@10 평균·표준편차·학습 시간)
"""
from __future__ import annotations

import itertools
import json
import sys
import time

import numpy as np
import pandas as pd

from common import FEATURES, ROOT, Scaler, f_scores, group_folds, load, per_group_ndcg, tune_f
from rank_ann import RankANN


def n_params(d, hidden):
    sizes = [d, *hidden, 1]
    return sum(sizes[i] * sizes[i + 1] + sizes[i + 1] for i in range(len(sizes) - 1))


def cv_score(dev: pd.DataFrame, qrels, cfg: dict, folds, seeds=(0,)) -> tuple[float, float, list[float]]:
    scores = []
    for fold in folds:
        tr, va = dev[~dev["qid"].isin(fold)], dev[dev["qid"].isin(fold)]
        sc = Scaler().fit(tr[FEATURES].to_numpy(float))
        Xtr, Xva = sc.transform(tr[FEATURES].to_numpy(float)), sc.transform(va[FEATURES].to_numpy(float))
        for seed in seeds:
            m = RankANN(**cfg, seed=seed).fit(Xtr, tr["rel"].to_numpy(float), tr["group"].to_numpy())
            scores.append(per_group_ndcg(va, m.predict(Xva), qrels).mean())
    return float(np.mean(scores)), float(np.std(scores)), scores


def baselines(dev, qrels, folds) -> dict:
    """같은 5겹에서 기존 방식 점수: D(RRF 순위 그대로), F(규칙 가중치를 학습 겹에서 격자 조정)."""
    F, D = [], []
    for fold in folds:
        tr, va = dev[~dev["qid"].isin(fold)], dev[dev["qid"].isin(fold)]
        F.append(per_group_ndcg(va, f_scores(va, tune_f(tr, qrels)), qrels, drop_filtered=True).mean())
        D.append(per_group_ndcg(va, -va["rrf_rank"].to_numpy(float), qrels).mean())
    return {"D_rrf": [round(float(np.mean(D)), 4), round(float(np.std(D)), 4)],
            "F_rules": [round(float(np.mean(F)), 4), round(float(np.std(F)), 4)]}


def main(path: str) -> None:
    spec = json.loads((ROOT / path).read_text(encoding="utf-8"))
    df, qrels = load()
    dev = df[df["split"] == "dev"].reset_index(drop=True)
    folds = group_folds(dev["qid"].unique().tolist(), k=5, seed=0)
    bpath = ROOT / "results/cv_baselines.json"
    if not bpath.exists():
        (ROOT / "results").mkdir(exist_ok=True)
        bpath.write_text(json.dumps(baselines(dev, qrels, folds), indent=1), encoding="utf-8")
    print("기존 방식(같은 5겹):", bpath.read_text(encoding="utf-8"))
    keys = list(spec["grid"].keys())
    rows = []
    for vals in itertools.product(*spec["grid"].values()):
        cfg = {**spec["fixed"], **dict(zip(keys, vals))}
        cfg["hidden"] = tuple(cfg["hidden"])
        t0 = time.perf_counter()
        mean, sd, _ = cv_score(dev, qrels, cfg, folds, seeds=tuple(spec.get("seeds", [0, 1, 2])))
        sec = time.perf_counter() - t0
        rows.append({**{k: (str(list(v)) if isinstance(v, tuple) else v) for k, v in cfg.items()},
                     "params": n_params(len(FEATURES), cfg["hidden"]), "cv_ndcg10": round(mean, 4),
                     "cv_sd": round(sd, 4), "sec": round(sec, 1)})
        print(rows[-1], flush=True)
    out = pd.DataFrame(rows).sort_values("cv_ndcg10", ascending=False)
    (ROOT / "results").mkdir(exist_ok=True)
    out.to_csv(ROOT / f"results/cv_{spec['name']}.csv", index=False, encoding="utf-8-sig")
    print(out.head(8).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1])
