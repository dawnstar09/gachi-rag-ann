"""4단계: 최종 학습 + 시험용 학생 30명으로 딱 한 번 평가

1) 교차검증 1위 조건(results/cv_*.csv)으로 학습용 학생 30명 전체를 학습 (시드 5개)
2) 시험용 학생 30명에서 기존 방식과 비교
   D  기존 1차 검색(LSA + BM25 → RRF) 순위 그대로
   F  서비스 규칙 보정 (가중치 72가지 격자 중 학습용 학생에서 가장 좋은 값)
   선형 회귀(Ridge), 랜덤 포레스트: 같은 특징을 쓰는 신경망이 아닌 학습 모델 (비교 기준)
   ANN 순위 신경망 (RankNet 손실)
3) 같은 학생끼리 짝지어 ANN − F 차이의 신뢰구간(부트스트랩)과 윌콕슨 부호순위 검정
4) 특징 묶음을 빼 본 실험(무엇 덕분에 좋아졌나), 특징 묶음 섞기 중요도, 실제 학생 예시
5) 웹 데모·서비스용 모델 저장: results/ann_model.json

실행: python 04_train_eval.py
"""
from __future__ import annotations

import json

import koreanize_matplotlib  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from common import FEATURES, ROOT, Scaler, f_scores, load, per_group_ndcg, tune_f
from rank_ann import RankANN

SEEDS = [0, 1, 2, 3, 4]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b8b8b8"

RET = ["rrf_rank_pct", "rrf_score_qn", "lsa_cos_max", "lsa_cos_mean", "lsa_cos_qn", "lsa_rank_pct",
       "bm25_log", "bm25_qn", "bm25_rank_pct", "hit_ratio", "token_overlap"]
RULE = ["rule_level", "rule_goal", "rule_access", "rule_adopt", "rule_outcome", "filtered"]
GROUPS = {
    "목표 개념 일치 (규칙·필터)": ["rule_goal", "filtered", "q_has_concept"],
    "LSA 의미 유사도": ["lsa_cos_max", "lsa_cos_mean", "lsa_cos_qn", "lsa_rank_pct"],
    "BM25 낱말 점수": ["bm25_log", "bm25_qn", "bm25_rank_pct"],
    "1차 검색 순위 (RRF)": ["rrf_rank_pct", "rrf_score_qn", "hit_ratio"],
    "낱말 겹침": ["token_overlap"],
    "학교급": ["rule_level", "same_level"],
    "학습 접근 특성": ["rule_access", "doc_n_access", "q_n_access"],
    "교사 채택·성공 이력": ["rule_adopt", "rule_outcome"],
    "목표 수 범위": ["range_pair", "range_diff_norm"],
    "문서 종류·길이": ["doc_len_log", "doc_n_concepts", "is_case", "dt_chongron", "dt_guide"],
}


def style(ax, title=None):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=10)


def best_config() -> dict:
    cands = []
    for name in ("v1", "v2_round1", "v2_round2"):
        p = ROOT / f"results/cv_{name}.csv"
        if p.exists():
            d = pd.read_csv(p)
            d["set"] = name
            cands.append(d)
    allc = pd.concat(cands).sort_values("cv_ndcg10", ascending=False)
    top = allc.iloc[0]
    cfg = {"hidden": tuple(json.loads(top["hidden"])), "act": top["act"], "loss": top["loss"], "lr": float(top["lr"]),
           "l2": float(top["l2"]), "epochs": int(top["epochs"]), "batch_groups": int(top["batch_groups"])}
    return cfg, allc


def train_ann(tr, cfg, feats, seed):
    sc = Scaler().fit(tr[feats].to_numpy(float))
    m = RankANN(**cfg, seed=seed).fit(sc.transform(tr[feats].to_numpy(float)), tr["rel"].to_numpy(float),
                                       tr["group"].to_numpy())
    return m, sc


def summarize(name, s: pd.Series) -> dict:
    case = s[s.index.str.endswith("|case")].mean()
    cur = s[s.index.str.endswith("|curriculum")].mean()
    return {"model": name, "case": round(float(case), 4), "curriculum": round(float(cur), 4),
            "overall": round(float(s.mean()), 4)}


def main() -> None:
    df, qrels = load()
    dev, test = df[df.split == "dev"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)
    cfg, allc = best_config()
    print("최적 조건:", cfg)
    res: dict = {"best_config": {**cfg, "hidden": list(cfg["hidden"])}}

    per = {}
    per["D 기존 검색(RRF)"] = per_group_ndcg(test, -test["rrf_rank"].to_numpy(float), qrels)
    w = tune_f(dev, qrels)
    res["F_weights"] = w
    per["F 규칙 보정(서비스)"] = per_group_ndcg(test, f_scores(test, w), qrels, drop_filtered=True)

    sc = Scaler().fit(dev[FEATURES].to_numpy(float))
    Xd, Xt = sc.transform(dev[FEATURES].to_numpy(float)), sc.transform(test[FEATURES].to_numpy(float))
    ridge = Ridge(alpha=1.0).fit(Xd, dev["rel"])
    per["선형 회귀(Ridge)"] = per_group_ndcg(test, ridge.predict(Xt), qrels)
    rf_runs = []
    for seed in SEEDS:
        rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=seed, n_jobs=-1).fit(Xd, dev["rel"])
        rf_runs.append(per_group_ndcg(test, rf.predict(Xt), qrels))
    res["rf_total_nodes"] = int(sum(e.tree_.node_count for e in rf.estimators_))
    per["랜덤 포레스트"] = pd.concat(rf_runs, axis=1).mean(axis=1)

    ann_runs, models = [], []
    for seed in SEEDS:
        m, s2 = train_ann(dev, cfg, FEATURES, seed)
        models.append((m, s2))
        ann_runs.append(per_group_ndcg(test, m.predict(s2.transform(test[FEATURES].to_numpy(float))), qrels))
    ann_mat = pd.concat(ann_runs, axis=1)
    per["ANN 순위 신경망"] = ann_mat.mean(axis=1)
    res["ann_seed_overall"] = [round(float(c.mean()), 4) for c in ann_runs]

    table = [summarize(k, v) for k, v in per.items()]
    res["test_table"] = table
    print(pd.DataFrame(table).to_string(index=False))

    # 짝지은 비교: 같은 학생·문서 묶음끼리 점수 차이
    def paired(a, b):
        diff = (per[a] - per[b]).dropna()
        rng = np.random.default_rng(0)
        boots = [rng.choice(diff.values, len(diff), replace=True).mean() for _ in range(10000)]
        return {"mean_diff": round(float(diff.mean()), 4),
                "ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
                "wilcoxon_p": float(f"{wilcoxon(diff.values).pvalue:.2e}"), "wins": int((diff > 1e-9).sum()),
                "ties": int((diff.abs() <= 1e-9).sum()), "losses": int((diff < -1e-9).sum()), "n_groups": int(len(diff))}

    res["ann_vs_f"] = paired("ANN 순위 신경망", "F 규칙 보정(서비스)")
    res["ann_vs_rf"] = paired("ANN 순위 신경망", "랜덤 포레스트")
    res["ann_vs_d"] = paired("ANN 순위 신경망", "D 기존 검색(RRF)")
    print("ANN − F:", res["ann_vs_f"], "\nANN − RF:", res["ann_vs_rf"])
    diff = (per["ANN 순위 신경망"] - per["F 규칙 보정(서비스)"]).dropna()

    # 특징 묶음을 빼 본 실험
    abl = {}
    for name, feats in (("전부 (28개)", FEATURES), ("규칙 정보만 (F와 같은 6개 + RRF 순위)", RULE + ["rrf_rank_pct"]),
                        ("검색 신호만 (규칙 제외 11개)", RET)):
        runs = []
        for seed in SEEDS:
            m, s2 = train_ann(dev, cfg, feats, seed)
            runs.append(per_group_ndcg(test, m.predict(s2.transform(test[feats].to_numpy(float))), qrels))
        abl[name] = summarize(name, pd.concat(runs, axis=1).mean(axis=1))
    res["ablation"] = list(abl.values())
    print(pd.DataFrame(abl.values()).to_string(index=False))

    # 특징 묶음 섞기 중요도: 시험 데이터에서 묶음 열을 한꺼번에 섞으면 nDCG가 얼마나 떨어지나
    base = per["ANN 순위 신경망"].mean()
    imp = {}
    rng = np.random.default_rng(1)
    for gname, cols in GROUPS.items():
        drops = []
        for rep in range(5):
            t2 = test.copy()
            perm = rng.permutation(len(t2))
            t2[cols] = t2[cols].to_numpy()[perm]
            sc_runs = [per_group_ndcg(t2, m.predict(s2.transform(t2[FEATURES].to_numpy(float))), qrels).mean()
                       for m, s2 in models]
            drops.append(base - np.mean(sc_runs))
        imp[gname] = round(float(np.mean(drops)), 4)
    res["permutation_importance"] = dict(sorted(imp.items(), key=lambda x: -x[1]))
    print(res["permutation_importance"])

    # 실제 학생 예시: ANN이 F보다 가장 많이 나아진 사례 검색 1명, 가장 손해 본 1명
    import sys
    sys.path.insert(0, str(ROOT))
    from gachi_rag.rag.corpus import load_corpus
    titles = {d.id: d.title for col in load_corpus().values() for d in col}
    qs = {json.loads(l)["student"]["id"]: json.loads(l) for l in (ROOT / "data/eval/queries.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    m0, s0 = models[0]
    test["_ann"] = m0.predict(s0.transform(test[FEATURES].to_numpy(float)))
    test["_f"] = f_scores(test, w)
    examples = []
    case_diff = diff[diff.index.str.endswith("|case")]
    for g in (case_diff.idxmax(), case_diff.idxmin()):
        sub = test[test.group == g]
        qrel = qrels.get(g, {})
        st = qs[g.split("|")[0]]["student"]
        top = lambda s, drop=False: [  # noqa: E731
            {"title": titles[d], "rel": int(qrel.get(d, 0))}
            for d in (sub[sub.filtered == 0] if drop else sub).sort_values([s, "rrf_rank"], ascending=[False, True])["doc_id"].head(5)]
        examples.append({
            "group": g, "goal": st["iep"]["long_goal"], "school_level": st["school_level"],
            "access_notes": st["access"]["notes"], "perf_notes": st["performance"]["notes"],
            "ndcg": {"D": round(float(per["D 기존 검색(RRF)"][g]), 3), "F": round(float(per["F 규칙 보정(서비스)"][g]), 3),
                     "ANN": round(float(per["ANN 순위 신경망"][g]), 3)},
            "top5": {"D": [{"title": titles[d], "rel": int(qrel.get(d, 0))} for d in sub.sort_values("rrf_rank")["doc_id"].head(5)],
                     "F": top("_f", drop=True), "ANN": top("_ann")},
        })
    res["examples"] = examples

    # 저장: 결과·모델
    (ROOT / "results/test_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.DataFrame(table).to_csv(ROOT / "results/model_comparison.csv", index=False, encoding="utf-8-sig")
    m0, s0 = models[0]
    (ROOT / "results/ann_model.json").write_text(json.dumps({
        "features": FEATURES, "mean": s0.mu.round(6).tolist(), "std": s0.sd.round(6).tolist(),
        "config": res["best_config"], **m0.to_dict(), "seed": 0,
        "note": "학습용 학생 30명(합성 정답)으로 학습. 점수가 높을수록 위로."}, ensure_ascii=False), encoding="utf-8")

    # ---------- 그림 5: 모델 비교 ----------
    fig, ax = plt.subplots(figsize=(8, 4.2))
    names = [t["model"] for t in table]
    x = np.arange(len(names))
    for j, (key, color, lab) in enumerate((("case", BLUE, "수업 사례 검색"), ("curriculum", ORANGE, "교육과정 검색"))):
        vals = [t[key] for t in table]
        bars = ax.bar(x + (j - 0.5) * 0.36, vals, width=0.34, color=color, label=lab, edgecolor="white", linewidth=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x, [n.replace(" ", "\n", 1) for n in names], fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("nDCG@10 (시험용 학생 30명)", color=INK2, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    style(ax, "재정렬 방식별 검색 정확도")
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK2, ncol=2)
    fig.tight_layout()
    fig.savefig(ROOT / "figures/fig5_model_comparison.png", dpi=170)
    plt.close(fig)

    # ---------- 그림 6: 생성형 AI 후보 탐색 ----------
    base_cv = json.loads((ROOT / "results/cv_baselines.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(7.2, 4))
    sets = [("v1", "1차 프롬프트\n(맥락 없음, 4개)"), ("v2_round1", "2차 프롬프트\n1라운드 (18개)"),
            ("v2_round2", "2차 프롬프트\n2라운드 (18개)")]
    for i, (k, lab) in enumerate(sets):
        v = allc[allc.set == k]["cv_ndcg10"].to_numpy()
        jit = np.random.default_rng(i).uniform(-0.12, 0.12, len(v))
        ax.scatter(np.full(len(v), i) + jit, v, s=36, color=BLUE, alpha=0.85, edgecolor="white", linewidth=1, zorder=3)
        ax.text(i + 0.2, v.max(), f"최고 {v.max():.3f}", fontsize=8.5, color=INK2, va="center")
    ax.axhline(base_cv["F_rules"][0], color=INK2, linestyle="--", linewidth=1)
    ax.text(2.85, base_cv["F_rules"][0] + 0.001, f"규칙 보정 F {base_cv['F_rules'][0]:.3f}", fontsize=8.5, color=INK2,
            va="bottom", ha="right")
    ax.set_xticks(range(len(sets)), [s[1] for s in sets], fontsize=9)
    ax.set_xlim(-0.5, 2.9)
    ax.set_ylabel("교차검증 nDCG@10 (학습용 학생 30명)", color=INK2, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    style(ax, "생성형 AI가 제안한 후보의 교차검증 점수")
    fig.tight_layout()
    fig.savefig(ROOT / "figures/fig6_condition_search.png", dpi=170)
    plt.close(fig)

    # ---------- 그림 7: 중요도 ----------
    fig, ax = plt.subplots(figsize=(7.2, 4))
    items = list(res["permutation_importance"].items())[::-1]
    ax.barh(range(len(items)), [v for _, v in items], color=BLUE, height=0.6)
    for i, (_, v) in enumerate(items):
        ax.text(max(v, 0) + 0.004, i, f"{v:.3f}", va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(len(items)), [k for k, _ in items], fontsize=9)
    ax.set_xlabel("이 묶음을 섞었을 때 nDCG@10이 떨어진 양", color=INK2, fontsize=9)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    style(ax, "ANN이 기대는 정보 (특징 묶음 섞기)")
    fig.tight_layout()
    fig.savefig(ROOT / "figures/fig7_feature_importance.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
