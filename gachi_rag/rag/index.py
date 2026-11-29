"""Dense(FAISS) / Sparse(BM25, BGE-M3 lexical) 인덱스.

BGE-M3 sparse 출력은 FAISS로 처리하지 않는다(희소 가중치 dict 내적을 별도 인덱스로 계산).
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from .text import tokenize

try:
    import faiss  # type: ignore
except ImportError:  # faiss 없으면 numpy 내적
    faiss = None


class DenseIndex:
    def __init__(self, vectors: np.ndarray):
        self.vectors = np.ascontiguousarray(vectors.astype("float32"))
        if faiss is not None:
            self.index = faiss.IndexFlatIP(self.vectors.shape[1])  # 정규화 벡터 → 코사인
            self.index.add(self.vectors)
        else:
            self.index = None

    def search(self, q: np.ndarray, k: int) -> list[tuple[int, float]]:
        q = np.ascontiguousarray(q.reshape(1, -1).astype("float32"))
        k = min(k, len(self.vectors))
        if self.index is not None:
            scores, ids = self.index.search(q, k)
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
        s = self.vectors @ q[0]
        order = np.argsort(-s)[:k]
        return [(int(i), float(s[i])) for i in order]


class BM25Index:
    def __init__(self, texts: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lens = np.array([sum(d.values()) for d in self.docs], dtype="float32")
        self.avg = float(self.lens.mean()) if len(self.lens) else 1.0
        df: Counter = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.postings: dict[str, list[int]] = defaultdict(list)
        for i, d in enumerate(self.docs):
            for t in d:
                self.postings[t].append(i)

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for t in set(tokenize(query)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i in self.postings[t]:
                tf = self.docs[i][t]
                denom = tf + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg)
                scores[i] += idf * tf * (self.k1 + 1) / denom
        return sorted(scores.items(), key=lambda x: -x[1])[:k]


class LexicalWeightIndex:
    """BGE-M3 lexical_weights(토큰id→가중치 dict) 내적 검색."""

    def __init__(self, doc_weights: list[dict]):
        self.postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for i, w in enumerate(doc_weights):
            for tok, v in w.items():
                self.postings[str(tok)].append((i, float(v)))

    def search_weights(self, qw: dict, k: int) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for tok, v in qw.items():
            for i, dv in self.postings.get(str(tok), []):
                scores[i] += float(v) * dv
        return sorted(scores.items(), key=lambda x: -x[1])[:k]


def rrf(ranked_lists: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion. 점수 척도가 다른 검색 결과를 순위만으로 합친다."""
    scores: dict[int, float] = defaultdict(float)
    for lst in ranked_lists:
        for rank, doc in enumerate(lst):
            scores[doc] += 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda x: -x[1])
