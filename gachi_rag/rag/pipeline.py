"""검색 파이프라인.

학생 프로필 + IEP → 구조화 → (다중 검색문) → Dense / Sparse → RRF → (Reranker) → (규칙 보정) → Top-K

실험 A~F는 RetrieverConfig 만 바꿔서 같은 코드로 돌린다(eval/run_experiments.py).
"""
from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from .. import config
from .corpus import Doc, load_corpus
from .embedders import BgeM3Embedder, make_embedder
from .index import BM25Index, DenseIndex, LexicalWeightIndex, rrf
from .query import StructuredQuery, llm_queries, template_queries
from .reranker import make_reranker
from .rules import RuleWeights, explain, rescore


@dataclass
class RetrieverConfig:
    embedder: Optional[str] = "lsa"      # None 이면 dense 안 씀
    sparse: Optional[str] = None         # None | bm25 | bge-m3
    rewrite: Optional[str] = None        # None(원문 그대로) | template | llm
    reranker: Optional[str] = None       # None | 모델 이름
    rules: bool = False
    weights: RuleWeights = field(default_factory=RuleWeights)
    k_candidates: int = 40
    k_final: int = 5
    rrf_k: int = 60

    def label(self) -> str:
        parts = [self.embedder or "-", self.sparse or "-", self.rewrite or "raw",
                 self.reranker or "-", "rules" if self.rules else "-"]
        return "|".join(parts)

    def to_dict(self):
        d = asdict(self)
        d["weights"] = self.weights.to_dict()
        return d


class _CollectionIndex:
    def __init__(self, docs: list[Doc]):
        self.docs = docs
        self.texts = [d.full_text for d in docs]
        self.dense: dict[str, tuple[Any, DenseIndex]] = {}
        self.bm25: Optional[BM25Index] = None
        self.lex: Optional[LexicalWeightIndex] = None

    _lock = threading.RLock()  # 첫 인덱스 생성이 여러 스레드에서 동시에 일어나지 않게

    def dense_for(self, name: str, shared_models: dict[str, Any]):
        with self._lock:
            return self._dense_for(name, shared_models)

    def _dense_for(self, name: str, shared_models: dict[str, Any]):
        if name not in self.dense:
            emb = shared_models.get(name)
            if emb is None:
                emb = make_embedder(name)
                shared_models[name] = emb
            if emb.name == "lsa" and getattr(emb, "_vec", None) is None:
                # LSA는 전체 코퍼스(교육과정+사례)로 한 번 학습
                allc = load_corpus()
                emb.fit([d.full_text for col in allc.values() for d in col])
            if isinstance(emb, BgeM3Embedder):
                vecs, lex = emb.encode_full(self.texts)
                self.lex = LexicalWeightIndex(lex)
            else:
                vecs = emb.encode_docs(self.texts)
            self.dense[name] = (emb, DenseIndex(vecs))
        return self.dense[name]

    def bm25_index(self) -> BM25Index:
        with self._lock:
            return self._bm25()

    def _bm25(self) -> BM25Index:
        if self.bm25 is None:
            self.bm25 = BM25Index(self.texts)
        return self.bm25


class Retriever:
    def __init__(self):
        corpus = load_corpus()
        self.cols = {name: _CollectionIndex(docs) for name, docs in corpus.items()}
        self.models: dict[str, Any] = {}
        self.rerankers: dict[str, Any] = {}

    def _reranker(self, name: Optional[str]):
        if not name:
            return None
        if name not in self.rerankers:
            self.rerankers[name] = make_reranker(name)
        return self.rerankers[name]

    def queries_for(self, q: StructuredQuery, cfg: RetrieverConfig) -> tuple[list[str], dict[str, Any]]:
        if cfg.rewrite == "llm":
            return llm_queries(q)
        if cfg.rewrite == "template":
            return template_queries(q), {"method": "template"}
        # 기존 방식: 프로필 자유서술 원문을 그대로 검색문으로
        return [q.raw_text or q.goal], {"method": "raw"}

    def search(self, q: StructuredQuery, cfg: RetrieverConfig, collection: str = "case",
               queries: Optional[list[str]] = None) -> dict[str, Any]:
        t0 = time.perf_counter()
        col = self.cols[collection]
        info: dict[str, Any] = {}
        if queries is None:
            queries, info = self.queries_for(q, cfg)
        t_rw = time.perf_counter()

        lists: list[list[int]] = []
        emb = None
        if cfg.embedder:
            emb, dindex = col.dense_for(cfg.embedder, self.models)
            qv = emb.encode_queries(queries)
            for v in qv:
                lists.append([i for i, _ in dindex.search(v, cfg.k_candidates)])
        if cfg.sparse == "bm25":
            bm = col.bm25_index()
            for qs in queries:
                lists.append([i for i, _ in bm.search(qs, cfg.k_candidates)])
        elif cfg.sparse == "bge-m3":
            m = self.models.get("bge-m3") or BgeM3Embedder()
            self.models["bge-m3"] = m
            if col.lex is None:
                col.dense_for("bge-m3", self.models)
            _, qlex = m.encode_full(queries)
            for w in qlex:
                lists.append([i for i, _ in col.lex.search_weights(w, cfg.k_candidates)])
        t_ret = time.perf_counter()

        fused = rrf(lists, cfg.rrf_k)[: cfg.k_candidates] if len(lists) > 1 else (
            [(i, 1.0 / (cfg.rrf_k + r + 1)) for r, i in enumerate(lists[0])] if lists else [])
        cands = [(col.docs[i], s) for i, s in fused]

        rr = self._reranker(cfg.reranker)
        if rr is not None and cands:
            rq = " / ".join(queries)
            scores = rr.score(rq, [d.full_text for d, _ in cands])
            cands = sorted(zip([d for d, _ in cands], scores), key=lambda x: -x[1])
        t_rr = time.perf_counter()

        dropped: list[dict[str, Any]] = []
        if cfg.rules:
            scored, dropped = rescore(cands, q, cfg.weights)
            ranked = [(d, s, f) for d, s, f in scored]
        else:
            ranked = [(d, s, {}) for d, s in cands]
        t_end = time.perf_counter()

        return {
            "queries": queries,
            "query_info": info,
            "results": [
                {"doc": d, "score": float(s), "features": f, "why": explain(f) if f else ""}
                for d, s, f in ranked
            ],
            "dropped": dropped,
            "timings_ms": {
                "rewrite": round((t_rw - t0) * 1000, 1), "retrieve": round((t_ret - t_rw) * 1000, 1),
                "rerank": round((t_rr - t_ret) * 1000, 1), "rules": round((t_end - t_rr) * 1000, 1),
                "total": round((t_end - t0) * 1000, 1),
            },
        }


_retriever: Optional[Retriever] = None


_init_lock = threading.Lock()


def get_retriever() -> Retriever:
    global _retriever
    with _init_lock:
        if _retriever is None:
            _retriever = Retriever()
    return _retriever


BEST_PATH = config.BACKEND_DIR / "eval" / "results" / "best_config.json"


def best_from_experiments() -> Optional[RetrieverConfig]:
    """모델 비교 실험(run_experiments.py)이 저장한 최고 구성. GACHI_USE_BEST=0 이면 쓰지 않는다."""
    import json
    import os

    if os.getenv("GACHI_USE_BEST", "1") == "0" or not BEST_PATH.exists():
        return None
    try:
        c = json.loads(BEST_PATH.read_text(encoding="utf-8"))["config"]
        w = RuleWeights(**c.get("weights", {}))
        rw = c.get("rewrite")
        if rw == "llm" and not config.llm_enabled():
            rw = "template"
        return RetrieverConfig(embedder=c.get("embedder"), sparse=c.get("sparse"), rewrite=rw,
                               reranker=c.get("reranker"), rules=bool(c.get("rules")), weights=w)
    except Exception:
        return None


def collection_config(collection: str, base: RetrieverConfig) -> RetrieverConfig:
    """컬렉션별 실험 결과(best_config.json 의 collections)에서 재작성 여부·규칙 가중치만 가져온다.
    임베딩·sparse·reranker 는 base(사례 검색 기준)와 같게 둔다: 서버에 모델을 하나만 올려 메모리·지연을 아끼기 위해.
    근거(2026-10-24 실험): 교육과정은 KURE 가 LSA 보다 nDCG@10 +0.008(test 30문항, 오차 수준)뿐인데 지연은 약 9배·모델 2.3GB.
    반면 재작성은 교육과정에서 0.582 → 0.402 로 크게 떨어져서 컬렉션별로 끄는 게 효과가 크다."""
    import copy
    import json
    import os

    cfg = copy.deepcopy(base)
    if os.getenv("GACHI_USE_BEST", "1") == "0" or not BEST_PATH.exists():
        return cfg
    try:
        c = json.loads(BEST_PATH.read_text(encoding="utf-8"))["collections"][collection]["config"]
    except Exception:
        return cfg
    rw = c.get("rewrite")
    if rw == "llm" and not config.llm_enabled():
        rw = "template"
    cfg.rewrite = rw
    cfg.rules = bool(c.get("rules"))
    cfg.weights = RuleWeights(**c.get("weights", {}))
    return cfg


def runtime_config() -> RetrieverConfig:
    """서비스에서 쓰는 설정. 실험 최고 구성이 있으면 그걸, 없으면 환경변수. 모델 로드가 안 되면 오프라인 구성으로 내려간다."""
    best = best_from_experiments()
    if best is not None:
        if best.rewrite is None and config.USE_QUERY_REWRITE:
            best.rewrite = "llm" if config.llm_enabled() else "template"
        return best
    emb = config.EMBEDDER if config.EMBEDDER not in ("tfidf",) else "lsa"
    cfg = RetrieverConfig(
        embedder=emb,
        sparse=config.SPARSE if config.SPARSE in ("bm25", "bge-m3") else None,
        rewrite=("llm" if config.llm_enabled() else "template") if config.USE_QUERY_REWRITE else None,
        reranker=None if config.RERANKER in ("", "none") else config.RERANKER,
        rules=config.USE_RULES,
    )
    return cfg


_effective: Optional[RetrieverConfig] = None
_fallback_note: str = ""
_eff_lock = threading.Lock()


def effective_config_nowait() -> tuple[Optional[RetrieverConfig], str]:
    """모델을 아직 올리는 중이면 (None, '준비 중')을 바로 돌려준다(상태 화면이 멈추지 않게)."""
    if _effective is not None:
        return _effective, _fallback_note
    return None, "검색 모델 준비 중"


def effective_config() -> tuple[RetrieverConfig, str]:
    with _eff_lock:
        return _effective_config()


def _effective_config() -> tuple[RetrieverConfig, str]:
    """실제로 로드 가능한 구성을 한 번 확인해 고정한다."""
    global _effective, _fallback_note
    if _effective is not None:
        return _effective, _fallback_note
    cfg = runtime_config()
    r = get_retriever()
    notes = []
    try:
        if cfg.embedder:
            r.cols["case"].dense_for(cfg.embedder, r.models)
    except Exception as e:
        notes.append(f"임베더 {cfg.embedder} 로드 실패 → lsa ({type(e).__name__})")
        cfg.embedder = "lsa"
    if cfg.sparse == "bge-m3":
        try:
            r.cols["case"].dense_for("bge-m3", r.models)
        except Exception as e:
            notes.append(f"bge-m3 sparse 로드 실패 → bm25 ({type(e).__name__})")
            cfg.sparse = "bm25"
    if cfg.reranker:
        try:
            r._reranker(cfg.reranker)
        except Exception as e:
            notes.append(f"Reranker {cfg.reranker} 로드 실패 → 사용 안 함 ({type(e).__name__})")
            cfg.reranker = None
    _effective, _fallback_note = cfg, "; ".join(notes)
    return cfg, _fallback_note


def retrieve_for_student(student: dict[str, Any], goal: Optional[str] = None, k: int = 3) -> dict[str, Any]:
    from .query import from_student

    cfg, note = effective_config()
    q = from_student(student, goal)
    r = get_retriever()
    queries, info = r.queries_for(q, cfg)
    cur_cfg = collection_config("curriculum", cfg)
    cur_queries = queries if cur_cfg.rewrite == cfg.rewrite else r.queries_for(q, cur_cfg)[0]
    cur = r.search(q, cur_cfg, "curriculum", queries=cur_queries)
    case = r.search(q, cfg, "case", queries=queries)
    return {
        "structured": q.to_dict(),
        "queries": queries,
        "query_info": info,
        "curriculum": cur["results"][:k],
        "cases": case["results"][:k],
        "dropped": case["dropped"][:10],
        "timings_ms": {"curriculum": cur["timings_ms"]["total"], "case": case["timings_ms"]["total"]},
        "config": cfg.label(),
        "fallback_note": note,
    }
