"""순위 매기기용 인공신경망(ANN) — numpy로 직접 구현.

후보 문서 하나의 특징 벡터 x를 넣으면 점수 s = f(x) 하나가 나온다. 학생 한 명의 후보 40개를 점수 순으로
줄 세운 것이 재정렬 결과다. 구조: 입력 → 은닉층(1~2개) → 출력 1개.

손실 함수 3가지 (비교 실험용)
- mse        : 점수가 정답 등급(0~3)과 같아지도록 (pointwise, 문서를 하나씩 따로 봄)
- ranknet    : 같은 학생 후보 중 등급이 높은 문서 i가 낮은 문서 j보다 점수가 높도록
               L = log(1 + exp(-(s_i - s_j)))   (Burges 외, 2005, RankNet)
- lambdarank : ranknet과 같되, 두 문서의 자리를 바꿨을 때 nDCG가 얼마나 변하는지(|ΔnDCG|)로 쌍마다 가중치
               (Burges, 2010, From RankNet to LambdaRank to LambdaMART). 위쪽 순위 실수를 더 크게 벌준다.

최적화는 Adam (Kingma & Ba, 2015), 가중치 감쇠(L2)로 과적합을 줄인다.
"""
from __future__ import annotations

import numpy as np


class RankANN:
    def __init__(self, hidden=(32, 16), act="relu", loss="lambdarank", lr=3e-3, l2=1e-3, epochs=80,
                 batch_groups=8, seed=0):
        self.hidden, self.act, self.loss = tuple(hidden), act, loss
        self.lr, self.l2, self.epochs, self.batch_groups, self.seed = lr, l2, epochs, batch_groups, seed
        self.history: list[float] = []

    # ---------- 신경망 기본 ----------
    def _init(self, d: int) -> None:
        rng = np.random.default_rng(self.seed)
        sizes = [d, *self.hidden, 1]
        self.W, self.b = [], []
        for i in range(len(sizes) - 1):
            # ReLU는 He 초기화, tanh는 Xavier(LeCun) 초기화: 층을 지나도 신호 크기가 비슷하게 유지되도록
            scale = np.sqrt(2.0 / sizes[i]) if self.act == "relu" else np.sqrt(1.0 / sizes[i])
            self.W.append(rng.normal(0.0, scale, (sizes[i], sizes[i + 1])))
            self.b.append(np.zeros(sizes[i + 1]))
        self._m = [np.zeros_like(p) for p in self.W + self.b]
        self._v = [np.zeros_like(p) for p in self.W + self.b]
        self._t = 0

    def _a(self, z):
        return np.maximum(z, 0.0) if self.act == "relu" else np.tanh(z)

    def _da(self, z, a):
        return (z > 0).astype(z.dtype) if self.act == "relu" else 1.0 - a * a

    def forward(self, X: np.ndarray):
        acts, pre = [X], []
        h = X
        for li, (W, b) in enumerate(zip(self.W, self.b)):
            z = h @ W + b
            pre.append(z)
            h = z if li == len(self.W) - 1 else self._a(z)  # 마지막 층은 선형(점수)
            acts.append(h)
        return h[:, 0], (pre, acts)

    def backward(self, cache, dL_ds: np.ndarray):
        pre, acts = cache
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        delta = dL_ds[:, None]
        for li in range(len(self.W) - 1, -1, -1):
            gW[li] = acts[li].T @ delta
            gb[li] = delta.sum(0)
            if li > 0:
                delta = (delta @ self.W[li].T) * self._da(pre[li - 1], acts[li])
        return gW, gb

    # ---------- 손실: 학생 한 명(그룹)의 후보 점수 s, 정답 등급 y ----------
    def group_loss_grad(self, s: np.ndarray, y: np.ndarray):
        if self.loss == "mse":
            r = s - y
            return float(np.mean(r * r)), 2.0 * r / len(y)
        M = (y[:, None] > y[None, :]).astype(float)  # i가 j보다 등급이 높은 쌍
        if M.sum() == 0:
            return 0.0, np.zeros_like(s)
        diff = s[:, None] - s[None, :]
        if self.loss == "lambdarank":
            gain = 2.0 ** y - 1.0
            order = np.argsort(-s, kind="stable")
            pos = np.empty_like(order)
            pos[order] = np.arange(len(s))
            disc = 1.0 / np.log2(pos + 2.0)
            ideal = np.sort(gain)[::-1]
            idcg = float(np.sum(ideal / np.log2(np.arange(len(s)) + 2.0)))
            w = np.abs(gain[:, None] - gain[None, :]) * np.abs(disc[:, None] - disc[None, :]) / max(idcg, 1e-12)
            Mw = M * w
        else:
            Mw = M
        norm = Mw.sum()
        if norm <= 0:
            return 0.0, np.zeros_like(s)
        loss = float(np.sum(Mw * np.logaddexp(0.0, -diff)) / norm)
        lam = Mw / (1.0 + np.exp(np.clip(diff, -50, 50)))  # = Mw * sigmoid(-(s_i - s_j))
        dLds = (-lam.sum(1) + lam.sum(0)) / norm
        return loss, dLds

    # ---------- 학습 ----------
    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> "RankANN":
        self._init(X.shape[1])
        rng = np.random.default_rng(self.seed + 1)
        idx_by_g = [np.flatnonzero(groups == g) for g in np.unique(groups)]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for _ in range(self.epochs):
            rng.shuffle(idx_by_g)
            ep_loss = 0.0
            for start in range(0, len(idx_by_g), self.batch_groups):
                batch = idx_by_g[start:start + self.batch_groups]
                gW = [np.zeros_like(W) for W in self.W]
                gb = [np.zeros_like(b) for b in self.b]
                for ix in batch:
                    s, cache = self.forward(X[ix])
                    loss, dLds = self.group_loss_grad(s, y[ix])
                    ep_loss += loss
                    a, c = self.backward(cache, dLds)
                    for k in range(len(gW)):
                        gW[k] += a[k] / len(batch)
                        gb[k] += c[k] / len(batch)
                for k in range(len(gW)):
                    gW[k] += self.l2 * self.W[k]  # 가중치 감쇠(편향은 제외)
                self._t += 1
                params, grads = self.W + self.b, gW + gb
                for k, (p, g) in enumerate(zip(params, grads)):
                    self._m[k] = beta1 * self._m[k] + (1 - beta1) * g
                    self._v[k] = beta2 * self._v[k] + (1 - beta2) * g * g
                    mh = self._m[k] / (1 - beta1 ** self._t)
                    vh = self._v[k] / (1 - beta2 ** self._t)
                    p -= self.lr * mh / (np.sqrt(vh) + eps)
            self.history.append(ep_loss / max(1, len(idx_by_g)))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[0]

    def to_dict(self) -> dict:
        return {"hidden": list(self.hidden), "act": self.act, "loss": self.loss,
                "W": [w.round(6).tolist() for w in self.W], "b": [b.round(6).tolist() for b in self.b]}
