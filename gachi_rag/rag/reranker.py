"""Cross-Encoder Reranker. 검색문과 후보 문서를 함께 넣어 적합도를 다시 매긴다.

후보 모델 (HuggingFace):
- BAAI/bge-reranker-v2-m3      다국어, bge-m3 기반
- Dongjin-kr/ko-reranker       한국어 파인튜닝 (bge-reranker-large 기반)
"""
from __future__ import annotations

ALIASES = {
    "bge-reranker-v2-m3": "BAAI/bge-reranker-v2-m3",
    "ko-reranker": "Dongjin-kr/ko-reranker",
}


class CrossEncoderReranker:
    def __init__(self, name: str):
        from sentence_transformers import CrossEncoder

        self.name = name
        self.model = CrossEncoder(ALIASES.get(name, name), device="cpu", max_length=512)
        # (검색문, 문서) 점수 캐시: 같은 쌍을 다시 채점하지 않는다.
        # 왜: 규칙 가중치 조정(격자 72가지)은 후보 문서가 같고 규칙 점수만 바뀌는데, 캐시가 없으면
        # 재정렬 모델(CPU에서 쌍당 수십 ms~수백 ms)을 72번 다시 돌려 실험이 몇 시간씩 걸렸다.
        self._cache: dict[tuple[str, str], float] = {}

    def score(self, query: str, docs: list[str], progress: bool = False) -> list[float]:
        if not docs:
            return []
        todo = [d for d in dict.fromkeys(docs) if (query, d) not in self._cache]
        if todo:
            got = self.model.predict([(query, d) for d in todo], batch_size=16, show_progress_bar=progress)
            for d, v in zip(todo, got):
                self._cache[(query, d)] = float(v)
        return [self._cache[(query, d)] for d in docs]


def make_reranker(name: str | None):
    if not name or name == "none":
        return None
    return CrossEncoderReranker(name)
