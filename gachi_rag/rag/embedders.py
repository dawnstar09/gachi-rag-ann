"""임베딩 모델 래퍼.

모델마다 공식 입력 형식이 다르므로 각 클래스에서 맞춘다.
- BAAI/bge-m3: 접두어 없음. dense + sparse(lexical weights) 동시 출력 (FlagEmbedding).
- nlpai-lab/KURE-v1: sentence-transformers, 접두어 없음 (bge-m3 기반 한국어 파인튜닝).
- intfloat/multilingual-e5-large: "query: " / "passage: " 접두어 필수.
- OpenAI text-embedding-3-large: API, 접두어 없음.
- lsa: 오프라인 폴백. TF-IDF(음절 n-gram) → TruncatedSVD 256차원 dense 벡터.

모델별 차원이 달라 인덱스는 모델별로 따로 만든다(index.py).
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .. import config


def _l2norm(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype="float32")
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1
    return x / n


class Embedder:
    name = "base"
    dim: Optional[int] = None

    def fit(self, docs: list[str]) -> "Embedder":  # 학습형 폴백만 사용
        return self

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


LSA_PRE = config.DATA_DIR / "lsa_pre.npz"  # python -m app.rag.prebuild_lsa 로 만든다


def _docs_hash(docs: list[str]) -> str:
    import hashlib

    return hashlib.sha256("\x1e".join(docs).encode("utf-8")).hexdigest()


class LsaEmbedder(Embedder):
    """TF-IDF(음절 2~4그램) → 256차원 LSA.

    서버 속도: SVD 학습은 무료 서버(CPU 0.1개)에서 몇 분 걸리고, 그동안 scipy 희소행렬 곱이 파이썬 잠금(GIL)을 쥐어
    서버 전체가 응답을 못 했다(2026-10-24 진단: 시작 직후 스레드가 _randomized_range_finder 안에 있음).
    그래서 같은 코퍼스면 미리 계산해 둔 W = U·S⁻¹(문서 272 × 256, 약 280KB)로 components = Wᵀ·X 를 한 번 곱해 복원한다
    (0.01초, 원래 SVD 대비 상대오차 0.003%, 검색 순위 동일). 코퍼스가 바뀌면 해시가 달라져 원래대로 학습한다."""

    name = "lsa"

    def __init__(self, dim: int = 256):
        self.dim = dim
        self._vec = None
        self._comp = None  # (k, 어휘 수) = TruncatedSVD.components_

    def fit(self, docs: list[str]) -> "LsaEmbedder":
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=1)
        X = self._vec.fit_transform(docs)
        k = max(2, min(self.dim, X.shape[0] - 1, X.shape[1] - 1))
        W = self._precomputed(docs, k)
        if W is not None:
            self._comp = np.asarray((X.T @ W).T, dtype="float64")
        else:
            from sklearn.decomposition import TruncatedSVD

            self._comp = TruncatedSVD(n_components=k, random_state=0).fit(X).components_
        self.dim = k
        return self

    @staticmethod
    def _precomputed(docs: list[str], k: int):
        try:
            z = np.load(LSA_PRE, allow_pickle=False)
            if str(z["hash"]) == _docs_hash(docs) and int(z["k"]) == k:
                return z["W"].astype("float64")
        except Exception:
            pass
        return None

    @staticmethod
    def precompute(docs: list[str], path=LSA_PRE) -> dict:
        """원래 SVD 로 학습하고 W = U·S⁻¹ 을 저장한다."""
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True, min_df=1)
        X = vec.fit_transform(docs)
        k = max(2, min(256, X.shape[0] - 1, X.shape[1] - 1))
        svd = TruncatedSVD(n_components=k, random_state=0).fit(X)
        W = (svd.transform(X) / (svd.singular_values_ ** 2)).astype("float32")  # U·S / S² = U·S⁻¹
        np.savez_compressed(path, W=W, k=np.int64(k), hash=np.array(_docs_hash(docs)))
        comp = np.asarray((X.T @ W.astype("float64")).T)
        rel = float(np.linalg.norm(comp - svd.components_) / np.linalg.norm(svd.components_))
        return {"docs": len(docs), "k": k, "vocab": X.shape[1], "rel_error": rel}

    def _enc(self, texts: list[str]) -> np.ndarray:
        assert self._vec is not None, "fit() 먼저"
        return _l2norm(np.asarray(self._vec.transform(texts) @ self._comp.T))

    encode_queries = _enc
    encode_docs = _enc


class BgeM3Embedder(Embedder):
    """dense + sparse 를 같이 낸다. sparse 는 index.BgeM3SparseIndex 가 쓴다."""

    name = "bge-m3"
    dim = 1024

    def __init__(self, model_name: str = "BAAI/bge-m3"):
        from FlagEmbedding import BGEM3FlagModel

        self.model = BGEM3FlagModel(model_name, use_fp16=False)

    def encode_full(self, texts: list[str]):
        out = self.model.encode(texts, batch_size=16, max_length=512, return_dense=True,
                                return_sparse=True, return_colbert_vecs=False)
        return _l2norm(out["dense_vecs"]), out["lexical_weights"]

    def encode_queries(self, texts):
        return self.encode_full(texts)[0]

    encode_docs = encode_queries


class SentenceTransformerEmbedder(Embedder):
    def __init__(self, model_name: str, q_prefix: str = "", d_prefix: str = "", name: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name, device="cpu")
        self.q_prefix, self.d_prefix = q_prefix, d_prefix
        self.name = name or model_name
        # 새 버전 이름(get_embedding_dimension)이 있으면 그걸 쓴다(옛 이름은 경고만 뜸)
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = get_dim()

    def encode_queries(self, texts):
        return _l2norm(self.model.encode([self.q_prefix + t for t in texts], normalize_embeddings=True))

    def encode_docs(self, texts):
        # 문서가 많으면 오래 걸리므로 진행 막대를 보여 준다(멈춘 것처럼 보이지 않게)
        return _l2norm(self.model.encode([self.d_prefix + t for t in texts], normalize_embeddings=True,
                                         batch_size=16, show_progress_bar=len(texts) > 200))


class OpenAIEmbedder(Embedder):
    name = "openai"

    def __init__(self, model: str | None = None):
        from .. import llm

        if not config.llm_enabled():
            raise RuntimeError("OPENAI_API_KEY 없음")
        self._llm = llm
        self.model = model or config.OPENAI_EMBED_MODEL
        self.name = f"openai:{self.model}"

    def _enc(self, texts):
        vecs = self._llm.embed(texts, self.model)
        if vecs is None:
            raise RuntimeError("OpenAI 임베딩 실패")
        return _l2norm(np.array(vecs))

    encode_queries = _enc
    encode_docs = _enc


def make_embedder(name: str) -> Embedder:
    """이름으로 임베더 생성. 모델 로드 실패 시 예외를 그대로 올린다(호출 쪽에서 폴백 결정)."""
    name = name.lower()
    if name in ("lsa", "tfidf"):
        return LsaEmbedder()
    if name == "bge-m3":
        return BgeM3Embedder()
    if name == "kure":
        return SentenceTransformerEmbedder("nlpai-lab/KURE-v1", name="kure")
    if name == "e5":
        return SentenceTransformerEmbedder("intfloat/multilingual-e5-large", "query: ", "passage: ", name="e5")
    if name == "openai":
        return OpenAIEmbedder()
    raise ValueError(f"알 수 없는 임베더: {name}")
