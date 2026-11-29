"""발표 자료용 그림 (SDG 4 빨강 #C5192D · SDG 10 자홍 #DD1367 색 체계)

보고서용 그림(figures/fig*.png)과 같은 데이터를 쓰고, 색과 배경만 바꾼다.
실행: python 07_deck_figures.py → figures/deck/*.png
"""
from __future__ import annotations

from pathlib import Path

import koreanize_matplotlib  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures/deck"
OUT.mkdir(parents=True, exist_ok=True)

BG, GRID, TXT, MUTED = "#FFFFFF", "#EDE3E7", "#1B1220", "#7A6C73"
LIME, BLUE = "#DD1367", "#8C7F86"   # 강조(ANN·수업 사례) = SDG 10 자홍, 비교 대상 = 따뜻한 회색 (밝기로도 구분됨)
RAMP = ["#F6D3D9", "#EB8C9A", "#D8465C", "#A3142A"]  # 등급 0→3 (SDG 4 빨강 한 색의 밝기 단계)


def style(ax):
    ax.set_facecolor(BG)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=13)
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, facecolor=BG)
    plt.close(fig)


def main() -> None:
    df = pd.read_csv(ROOT / "iep_rag_preprocessed.csv")

    # 1) 순위별 적합 비율
    fig, ax = plt.subplots(figsize=(10, 5.56), facecolor=BG)
    bins = np.arange(0, 41, 5)
    lab = [f"{b+1}~{b+5}위" for b in bins[:-1]]
    for c, color, name in (("case", LIME, "수업 사례 검색"), ("curriculum", BLUE, "교육과정 검색")):
        sub = df[df.collection == c]
        rate = sub.groupby(pd.cut(sub["rrf_rank"], bins=bins, right=False, labels=lab), observed=False)["rel_bin"].mean() * 100
        ax.plot(range(len(lab)), rate.values, color=color, linewidth=3.5, marker="o", markersize=9, label=name)
        ax.annotate(f"{rate.values[0]:.0f}%", (0, rate.values[0]), xytext=(12, 2), textcoords="offset points",
                    color=TXT, fontsize=15, fontweight="bold")
    ax.set_xticks(range(len(lab)), lab)
    ax.set_ylim(0, 80)
    ax.set_ylabel("적합 문서(등급 2 이상) 비율 (%)", color=MUTED, fontsize=13)
    style(ax)
    ax.legend(frameon=False, fontsize=14, loc="upper right", labelcolor=TXT)
    fig.tight_layout()
    save(fig, "deck_fig1_rank.png")

    # 4) 등급별 신호
    keys = [("lsa_cos_max", "LSA 유사도"), ("bm25_qn", "BM25 (학생별 0~1)"), ("rule_goal", "규칙: 목표 개념")]
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.78), facecolor=BG)
    for ax, (k, name) in zip(axes, keys):
        bp = ax.boxplot([df[df.rel == g][k].values for g in range(4)], patch_artist=True, widths=0.6,
                        showfliers=False, medianprops={"color": TXT, "linewidth": 2.2})
        for p, col in zip(bp["boxes"], RAMP):
            p.set_facecolor(col)
            p.set_edgecolor(MUTED)
        for w in bp["whiskers"] + bp["caps"]:
            w.set_color(MUTED)
        ax.set_xticks([1, 2, 3, 4], ["0", "1", "2", "3"])
        ax.set_xlabel("정답 등급", color=MUTED, fontsize=12)
        style(ax)
        ax.set_title(name, loc="left", color=TXT, fontsize=15, fontweight="bold", pad=10)
    fig.tight_layout()
    save(fig, "deck_fig4_grade.png")

    # 8) 학습 곡선
    lc = pd.read_csv(ROOT / "results/learning_curve.csv")
    g = lc.groupby("n_students")
    fig, ax = plt.subplots(figsize=(9.6, 5.33), facecolor=BG)
    for key, color, name in (("ANN", LIME, "ANN 순위 신경망"), ("F", BLUE, "규칙 보정 F")):
        mu, lo, hi = g[key].mean(), g[key].quantile(0.1), g[key].quantile(0.9)
        ax.fill_between(mu.index, lo, hi, color=color, alpha=0.18, linewidth=0)
        ax.plot(mu.index, mu.values, color=color, linewidth=3.5, marker="o", markersize=9, label=name)
    ax.set_xticks([3, 5, 10, 15, 20, 25, 30])
    ax.set_xlabel("정답을 매긴 학습용 학생 수 (명)", color=MUTED, fontsize=13)
    ax.set_ylabel("nDCG@10 (시험용 30명)", color=MUTED, fontsize=13)
    ax.set_ylim(0.78, 0.89)
    style(ax)
    ax.legend(frameon=False, fontsize=14, loc="lower right", labelcolor=TXT)
    fig.tight_layout()
    save(fig, "deck_fig8_curve.png")
    print(sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
