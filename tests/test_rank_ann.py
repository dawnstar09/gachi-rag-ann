"""직접 구현한 역전파가 맞는지 수치 미분으로 확인한다 (기울기 검사).

해석적 기울기(역전파)와 수치 기울기 (L(w+h) - L(w-h)) / 2h 의 상대오차가 1e-5보다 작아야 통과.
실행: python -m pytest -q tests
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rank_ann import RankANN  # noqa: E402


def total_loss(m, X, y):
    s, _ = m.forward(X)
    return m.group_loss_grad(s, y)[0]


@pytest.mark.parametrize("loss", ["mse", "ranknet", "lambdarank"])
@pytest.mark.parametrize("act", ["relu", "tanh"])
def test_gradient_matches_numeric(loss, act):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(12, 5))
    y = rng.integers(0, 4, size=12).astype(float)
    m = RankANN(hidden=(6, 4), act=act, loss=loss, seed=3)
    m._init(5)
    # ReLU는 z=0에서 꺾여서, 은닉층 출력이 한 줄 전부 0이면 다음 층 z가 정확히 0이 되어 수치 미분이 어긋난다.
    # (처음 검사에서 실제로 걸렸던 부분: 버그가 아니라 꺾인 점) → 편향을 작은 난수로 옮겨 꺾인 점을 피해서 잰다.
    for b in m.b:
        b += rng.normal(0, 0.1, b.shape)
    s, cache = m.forward(X)
    _, dLds = m.group_loss_grad(s, y)
    gW, gb = m.backward(cache, dLds)
    h = 1e-6
    for P, G in list(zip(m.W, gW)) + list(zip(m.b, gb)):
        it = np.nditer(P, flags=["multi_index"])
        for _ in it:
            i = it.multi_index
            old = P[i]
            P[i] = old + h
            lp = total_loss(m, X, y)
            P[i] = old - h
            lm = total_loss(m, X, y)
            P[i] = old
            num = (lp - lm) / (2 * h)
            assert abs(num - G[i]) <= 1e-5 * max(1.0, abs(num) + abs(G[i])), (loss, act, i, num, G[i])


def test_learns_simple_order():
    """등급이 특징 하나로 정해지는 쉬운 문제에서 학습 후 순위가 맞아야 한다."""
    rng = np.random.default_rng(1)
    X = rng.normal(size=(400, 3))
    y = np.clip(np.round(X[:, 0] + 1.5), 0, 3)
    g = np.repeat(np.arange(10), 40)
    m = RankANN(hidden=(8,), loss="ranknet", epochs=60, seed=0).fit(X, y, g)
    s = m.predict(X)
    # 등급이 다른 문서 쌍 중 점수 순서가 맞는 비율
    hi, lo = np.where(y[:, None] > y[None, :])
    assert np.mean(s[hi] > s[lo]) > 0.9
