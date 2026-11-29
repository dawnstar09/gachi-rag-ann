"""5단계: 선생님 기록이 얼마나 쌓여야 ANN이 규칙을 이기나? + 선생님 판단이 흔들리면?

실제 서비스에서 정답 등급은 선생님이 "이 자료 맞아요/안 맞아요"를 누른 기록으로 쌓인다.
1) 학습 곡선: 학습용 학생을 3·5·10·15·20·25·30명만 써서 ANN을 학습하고, 같은 학생들로 규칙 가중치(F)도 다시 맞춘 뒤
   시험용 학생 30명에서 비교한다. 학생 수마다 무작위로 10번 뽑아 평균과 범위를 낸다.
2) 판단 흔들림(라벨 잡음): 학습 정답 등급을 확률 p로 ±1 바꿔(선생님마다·날마다 판단이 다른 상황) 학습한다.
   시험 정답은 그대로 둔다. p마다 5번 반복.

실행: python 05_learning_curve.py   (약 5분, 이미 계산한 CSV가 있으면 그림만 다시 그림. 다시 계산: --rerun)
"""
from __future__ import annotations

import json

import koreanize_matplotlib  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import FEATURES, ROOT, Scaler, f_scores, load, per_group_ndcg, tune_f
from rank_ann import RankANN

INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, GRAY, ORANGE = "#257de0", "#8a8a8a", "#f47230"


def style(ax, title):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="bold", pad=10)


def run_once(tr, test, qrels, cfg, seed):
    sc = Scaler().fit(tr[FEATURES].to_numpy(float))
    m = RankANN(**cfg, seed=seed).fit(sc.transform(tr[FEATURES].to_numpy(float)), tr["rel"].to_numpy(float),
                                       tr["group"].to_numpy())
    ann = per_group_ndcg(test, m.predict(sc.transform(test[FEATURES].to_numpy(float))), qrels).mean()
    f = per_group_ndcg(test, f_scores(test, tune_f(tr, qrels)), qrels, drop_filtered=True).mean()
    return float(ann), float(f)


def agg(df: pd.DataFrame, key: str) -> list[dict]:
    out = []
    for k, g in df.groupby(key):
        out.append({key: float(k) if key == "p" else int(k), "ANN_mean": round(g["ANN"].mean(), 4), "ANN_sd": round(g["ANN"].std(), 4),
                    "F_mean": round(g["F"].mean(), 4), "F_sd": round(g["F"].std(), 4),
                    "ANN_win_rate": round(float((g["ANN"] > g["F"]).mean()), 2)})
    return out


def main(rerun: bool = False) -> None:
    df, qrels = load()
    dev, test = df[df.split == "dev"].reset_index(drop=True), df[df.split == "test"].reset_index(drop=True)
    best = json.loads((ROOT / "results/test_results.json").read_text(encoding="utf-8"))["best_config"]
    cfg = {**best, "hidden": tuple(best["hidden"])}
    d_score = float(per_group_ndcg(test, -test["rrf_rank"].to_numpy(float), qrels).mean())
    qids = np.array(sorted(dev["qid"].unique()))

    lc_path, nz_path = ROOT / "results/learning_curve.csv", ROOT / "results/label_noise.csv"
    if rerun or not (lc_path.exists() and nz_path.exists()):
        compute(dev, test, qrels, cfg, qids)
    lc, nz = pd.read_csv(lc_path), pd.read_csv(nz_path)
    plot(lc, nz, d_score)


def compute(dev, test, qrels, cfg, qids) -> None:
    rows = []
    for n in (3, 5, 10, 15, 20, 25, 30):
        for rep in range(10):
            rng = np.random.default_rng(100 * n + rep)
            pick = set(rng.choice(qids, n, replace=False))
            ann, f = run_once(dev[dev.qid.isin(pick)], test, qrels, cfg, seed=rep)
            rows.append({"n_students": n, "rep": rep, "ANN": ann, "F": f})
        print(n, pd.DataFrame(rows).query("n_students == @n")[["ANN", "F"]].mean().round(4).to_dict(), flush=True)
    lc = pd.DataFrame(rows)
    lc.to_csv(ROOT / "results/learning_curve.csv", index=False)

    noise_rows = []
    for p in (0.0, 0.1, 0.2, 0.3, 0.4):
        for rep in range(5):
            rng = np.random.default_rng(1000 + int(p * 100) + rep)
            tr = dev.copy()
            flip = rng.random(len(tr)) < p
            step = rng.choice([-1, 1], len(tr))
            tr.loc[flip, "rel"] = np.clip(tr.loc[flip, "rel"] + step[flip], 0, 3)
            ann, f = run_once(tr, test, qrels, cfg, seed=rep)
            noise_rows.append({"p": p, "rep": rep, "ANN": ann, "F": f})
        print(p, pd.DataFrame(noise_rows).query("p == @p")[["ANN", "F"]].mean().round(4).to_dict(), flush=True)
    nz = pd.DataFrame(noise_rows)
    nz.to_csv(ROOT / "results/label_noise.csv", index=False)


def plot(lc: pd.DataFrame, nz: pd.DataFrame, d_score: float) -> None:
    summary = {"D_rrf": round(d_score, 4), "learning_curve": agg(lc, "n_students"), "label_noise": agg(nz, "p")}
    (ROOT / "results/learning_curve_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------- 그림 8: 학습 곡선 ----------
    g = lc.groupby("n_students")
    fig, ax = plt.subplots(figsize=(7.2, 4))
    for key, color, name in (("ANN", BLUE, "ANN 순위 신경망"), ("F", GRAY, "규칙 보정 F (같은 학생으로 다시 조정)")):
        mu, lo, hi = g[key].mean(), g[key].quantile(0.1), g[key].quantile(0.9)
        ax.fill_between(mu.index, lo, hi, color=color, alpha=0.15, linewidth=0)
        ax.plot(mu.index, mu.values, color=color, linewidth=2, marker="o", markersize=6, label=name)
    ax.set_ylim(0.78, 0.89)  # 기존 검색(학습 없음) 0.606은 범위 밖: 보고서 본문에 적음
    ax.set_xlabel("정답을 매긴 학습용 학생 수 (명)", color=INK2, fontsize=9)
    ax.set_ylabel("nDCG@10 (시험용 학생 30명)", color=INK2, fontsize=9)
    ax.set_xticks([3, 5, 10, 15, 20, 25, 30])
    ax.set_xlim(2, 34)
    style(ax, "선생님 기록이 몇 명분 쌓여야 할까 (10번 반복, 띠 = 10~90%)")
    ax.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(ROOT / "figures/fig8_learning_curve.png", dpi=170)
    plt.close(fig)

    # ---------- 그림 9: 판단 흔들림 ----------
    g = nz.groupby("p")
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for key, color, name in (("ANN", BLUE, "ANN 순위 신경망"), ("F", GRAY, "규칙 보정 F")):
        mu, sd = g[key].mean(), g[key].std()
        ax.errorbar(mu.index * 100, mu.values, yerr=sd.values, color=color, linewidth=2, marker="o", markersize=6,
                    capsize=3, label=name)
    ax.set_ylim(0.80, 0.89)
    ax.set_xlabel("학습 정답 중 등급이 ±1 바뀐 비율 (%)", color=INK2, fontsize=9)
    ax.set_ylabel("nDCG@10 (시험용)", color=INK2, fontsize=9)
    ax.set_xlim(-3, 48)
    style(ax, "선생님 판단이 흔들릴 때 (5번 반복, 막대 = 표준편차)")
    ax.legend(frameon=False, fontsize=9, loc="upper right", labelcolor=INK2)
    fig.tight_layout()
    fig.savefig(ROOT / "figures/fig9_label_noise.png", dpi=170)
    plt.close(fig)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    import sys
    main(rerun="--rerun" in sys.argv)
