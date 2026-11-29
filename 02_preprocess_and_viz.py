"""2단계: 전처리 + 시각화 → iep_rag_preprocessed.csv, figures/fig1~4

전처리 규칙 (근거는 보고서 2.3)
1. 중복: (학생, 문서 묶음, 문서) 쌍이 두 번 나오면 하나만 남긴다.
2. 결측: 목표 수 범위는 학생·문서 둘 다 있을 때만 비교할 수 있어서, 둘 다 있는지(range_pair)와
   차이(range_diff_norm)를 따로 만든다. 없는 칸을 0으로 채우면 '차이 0 = 딱 맞음'으로 잘못 읽히기 때문이다.
3. 치우친 값: BM25 점수와 문서 길이는 오른쪽 꼬리가 길어서 log1p / log 로 줄인다.
4. 학생별 정규화: 검색 점수의 크기는 학생 질의 길이에 따라 달라진다. 그래서 같은 학생의 후보 40개 안에서
   0~1로 맞춘 값(*_qn)을 쓴다. 신경망이 '이 학생 후보 중에서 몇 번째로 높은가'를 보게 하려는 것이다.
5. 범주형: 문서 묶음(사례/교육과정)과 문서 종류(사례/총론/지도 요령)는 원-핫으로 바꾼다.
6. 표준화(평균 0, 표준편차 1)는 학습 스크립트에서 학습 데이터로만 맞춘다(시험 데이터 정보가 새지 않게).

실행: python 02_preprocess_and_viz.py
"""
from __future__ import annotations

import json
from pathlib import Path

import koreanize_matplotlib  # noqa: F401  (한글 글꼴)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# 색: 데이터 시각화 기준 팔레트(파랑 단색 단계 = 크기, 파랑/주황 = 두 묶음 구분)
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, RED = "#257de0", "#f47230", "#ec4647"
SEQ = ["#cce3fd", "#84b9f3", "#2370cd", "#0e3d7e"]  # 등급 0→3

FEATURES = [
    # 1차 검색 신호
    "rrf_rank_pct", "rrf_score_qn", "lsa_cos_max", "lsa_cos_mean", "lsa_cos_qn", "lsa_rank_pct",
    "bm25_log", "bm25_qn", "bm25_rank_pct", "hit_ratio", "token_overlap",
    # 규칙 신호 (서비스 rules.py)
    "rule_level", "rule_goal", "rule_access", "rule_adopt", "rule_outcome", "filtered",
    # 문서·학생 정보
    "same_level", "doc_len_log", "doc_n_concepts", "doc_n_access", "q_n_access", "q_has_concept",
    "range_pair", "range_diff_norm", "is_case", "dt_chongron", "dt_guide",
]
FEATURE_KO = {
    "rrf_rank_pct": "RRF 순위(위일수록 1)", "rrf_score_qn": "RRF 점수(학생별 0~1)", "lsa_cos_max": "LSA 유사도 최대",
    "lsa_cos_mean": "LSA 유사도 평균", "lsa_cos_qn": "LSA 유사도(학생별 0~1)", "lsa_rank_pct": "LSA 최고 순위",
    "bm25_log": "BM25 점수(log)", "bm25_qn": "BM25(학생별 0~1)", "bm25_rank_pct": "BM25 최고 순위",
    "hit_ratio": "검색 목록 등장 비율", "token_overlap": "낱말 겹침 비율", "rule_level": "규칙: 학교급",
    "rule_goal": "규칙: 목표 개념", "rule_access": "규칙: 접근 특성", "rule_adopt": "규칙: 교사 채택",
    "rule_outcome": "규칙: 성공 이력", "filtered": "규칙 필터 제외", "same_level": "학교급 같음",
    "doc_len_log": "문서 길이(log)", "doc_n_concepts": "문서 개념 수", "doc_n_access": "문서 접근 태그 수",
    "q_n_access": "학생 접근 태그 수", "q_has_concept": "목표 개념 추출됨", "range_pair": "수 범위 비교 가능",
    "range_diff_norm": "수 범위 차이", "is_case": "사례 묶음", "dt_chongron": "총론 문서", "dt_guide": "지도 요령 문서",
}


def qnorm(df: pd.DataFrame, col: str) -> pd.Series:
    g = df.groupby(["qid", "collection"])[col]
    lo, hi = g.transform("min"), g.transform("max")
    return ((df[col] - lo) / (hi - lo).replace(0, np.nan)).fillna(0.0)


def style(ax, title=None):
    ax.set_facecolor("white")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=10)


def main() -> None:
    raw = pd.read_csv(ROOT / "data/raw_rerank_logs.csv")
    summary = {"raw_rows": len(raw)}

    # 1) 중복
    before = len(raw)
    df = raw.drop_duplicates(["qid", "collection", "doc_id"]).copy()
    summary["duplicates_removed"] = before - len(df)

    # 2) 결측: 수 범위
    summary["missing_q_goal_range"] = int(df["q_goal_range"].isna().sum())
    summary["missing_doc_goal_range"] = int(df["doc_goal_range"].isna().sum())
    pair = df["q_goal_range"].notna() & df["doc_goal_range"].notna()
    df["range_pair"] = pair.astype(int)
    diff = (df["q_goal_range"] - df["doc_goal_range"]).abs().clip(upper=20) / 20
    df["range_diff_norm"] = np.where(pair, diff, 0.0)

    # 3) 치우친 값
    summary["bm25_skew_before"] = round(float(df["bm25_max"].skew()), 2)
    df["bm25_log"] = np.log1p(df["bm25_max"])
    summary["bm25_skew_after"] = round(float(df["bm25_log"].skew()), 2)
    df["doc_len_log"] = np.log(df["doc_len"])

    # 4) 학생별 정규화와 순위 → 0~1
    n_in_q = df.groupby(["qid", "collection"])["doc_id"].transform("count")
    df["rrf_rank_pct"] = 1 - df["rrf_rank"] / (n_in_q - 1)
    df["rrf_score_qn"] = qnorm(df, "rrf_score")
    df["lsa_cos_qn"] = qnorm(df, "lsa_cos_max")
    df["bm25_qn"] = qnorm(df, "bm25_log")
    df["lsa_rank_pct"] = 1 - df["lsa_rank_best"].clip(upper=40) / 40
    df["bm25_rank_pct"] = 1 - df["bm25_rank_best"].clip(upper=40) / 40
    df["hit_ratio"] = df["n_lists_hit"] / df["n_lists"]

    # 5) 원-핫
    df["is_case"] = (df["collection"] == "case").astype(int)
    df["dt_chongron"] = (df["doc_type"] == "chongron").astype(int)
    df["dt_guide"] = (df["doc_type"] == "guide").astype(int)

    df["rel_bin"] = (df["rel"] >= 2).astype(int)
    keep = ["qid", "split", "collection", "doc_id", "doc_type", "rrf_rank"] + FEATURES + ["rel", "rel_bin", "n_rel_total"]
    out = df[keep]
    assert out[FEATURES].isna().sum().sum() == 0
    out.to_csv(ROOT / "iep_rag_preprocessed.csv", index=False, encoding="utf-8-sig")

    summary.update({
        "rows": len(out), "features": len(FEATURES), "queries": int(out["qid"].nunique()),
        "dev_queries": int(out[out.split == "dev"]["qid"].nunique()),
        "test_queries": int(out[out.split == "test"]["qid"].nunique()),
        "rel_counts": {c: out[out.collection == c]["rel"].value_counts().sort_index().to_dict() for c in ("case", "curriculum")},
        "filtered_rows": int(out["filtered"].sum()),
        "relevant_in_pool_rate": {},
    })
    # 정답(rel≥2) 중 후보 40개 안에 들어온 비율 = 재정렬로 올릴 수 있는 최대치
    for c in ("case", "curriculum"):
        sub = out[out.collection == c]
        in_pool = sub[sub.rel >= 2].groupby("qid").size()
        total = sub.groupby("qid")["n_rel_total"].first()
        summary["relevant_in_pool_rate"][c] = round(float(in_pool.reindex(total.index, fill_value=0).sum() / total.sum()), 3)

    # 상관 (스피어만, 정답 등급과)
    corr = out[FEATURES + ["rel"]].corr(method="spearman")["rel"].drop("rel").sort_values()
    summary["spearman_with_rel"] = {k: round(float(v), 3) for k, v in corr.items()}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/preprocess_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------- 그림 1: 정답이 후보 목록 어디에 있나 ----------
    fig, ax = plt.subplots(figsize=(7.2, 4))
    bins = np.arange(0, 41, 5)
    lab = [f"{b+1}~{b+5}위" for b in bins[:-1]]
    for c, color, name in (("case", BLUE, "수업 사례 검색"), ("curriculum", ORANGE, "교육과정 검색")):
        sub = out[out.collection == c]
        b = pd.cut(sub["rrf_rank"], bins=bins, right=False, labels=lab)
        rate = sub.groupby(b, observed=False)["rel_bin"].mean() * 100
        ax.plot(range(len(lab)), rate.values, color=color, linewidth=2, marker="o", markersize=6, label=name)
        ax.annotate(f"{rate.values[0]:.0f}%", (0, rate.values[0]), xytext=(8, 4), textcoords="offset points",
                    color=INK2, fontsize=9)
    ax.set_xticks(range(len(lab)), lab)
    ax.set_ylabel("적합 문서(등급 2 이상) 비율 (%)", color=INK2, fontsize=9)
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.3, len(lab) - 0.7)
    style(ax, "기존 검색(RRF) 순위별로 본 적합 문서 비율")
    ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(FIG / "fig1_relevance_by_rank.png", dpi=170)
    plt.close(fig)

    # ---------- 그림 2: 정답 등급 분포 ----------
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    names = {"case": "수업 사례 검색", "curriculum": "교육과정 검색"}
    for y, c in enumerate(("curriculum", "case")):
        vc = out[out.collection == c]["rel"].value_counts(normalize=True).reindex(range(4), fill_value=0) * 100
        left = 0.0
        for g in range(4):
            w = vc[g]
            ax.barh(y, w, left=left, color=SEQ[g], height=0.55, edgecolor="white", linewidth=2)
            if w > 6:
                ax.text(left + w / 2, y, f"{w:.0f}%", ha="center", va="center", fontsize=9,
                        color="white" if g >= 2 else INK)
            left += w
    ax.set_yticks([0, 1], [names["curriculum"], names["case"]])
    ax.set_xlim(0, 100)
    ax.set_xlabel("후보 문서 중 비율 (%)", color=INK2, fontsize=9)
    style(ax, "후보 문서 2,400개씩의 정답 등급 분포")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=SEQ[g]) for g in range(4)]
    ax.legend(handles, ["0 관련 없음", "1 조금", "2 적합", "3 매우 적합"], ncol=4, frameon=False, fontsize=8.5,
              loc="upper center", bbox_to_anchor=(0.5, -0.32), labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_label_distribution.png", dpi=170, bbox_inches="tight")
    plt.close(fig)

    # ---------- 그림 3: 정답 등급과의 상관 ----------
    fig, ax = plt.subplots(figsize=(7.2, 6.4))
    vals = corr.values
    ax.barh(range(len(corr)), vals, color=[BLUE if v >= 0 else RED for v in vals], height=0.62)
    ax.set_yticks(range(len(corr)), [FEATURE_KO[k] for k in corr.index], fontsize=8.5)
    for i, v in enumerate(vals):
        if abs(v) >= 0.25:  # 음수 막대는 막대 안쪽 끝에 흰 글씨로(축 이름과 겹치지 않게)
            ax.text(v + 0.015 if v >= 0 else v + 0.02, i, f"{v:.2f}", va="center", ha="left",
                    fontsize=8, color=INK2 if v >= 0 else "white")
    ax.axvline(0, color=INK2, linewidth=0.8)
    ax.set_xlim(-0.8, 0.8)
    ax.set_xlabel("스피어만 상관계수 (정답 등급과)", color=INK2, fontsize=9)
    style(ax, "특징 28개와 정답 등급의 상관")
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    fig.tight_layout()
    fig.savefig(FIG / "fig3_feature_correlation.png", dpi=170)
    plt.close(fig)

    # ---------- 그림 4: 등급별 신호 분포 (작은 그래프 3개) ----------
    keys = [("lsa_cos_max", "LSA 유사도 최대"), ("bm25_qn", "BM25 (학생별 0~1)"), ("rule_goal", "규칙: 목표 개념")]
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.2), sharey=False)
    for ax, (k, name) in zip(axes, keys):
        data = [out[out.rel == g][k].values for g in range(4)]
        bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=False,
                        medianprops={"color": INK, "linewidth": 1.4})
        for p, col in zip(bp["boxes"], SEQ):
            p.set_facecolor(col)
            p.set_edgecolor(INK2)
        for w in bp["whiskers"] + bp["caps"]:
            w.set_color(INK2)
        ax.set_xticks([1, 2, 3, 4], ["0", "1", "2", "3"])
        ax.set_xlabel("정답 등급", color=INK2, fontsize=9)
        style(ax, name)
        ax.title.set_fontsize(10)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_signals_by_grade.png", dpi=170)
    plt.close(fig)

    print(json.dumps(summary, ensure_ascii=False, indent=1)[:2500])


if __name__ == "__main__":
    main()
