"""검색용 LSA 를 미리 계산해 data/lsa_pre.npz 에 저장한다(코퍼스를 바꾸면 다시 실행).
사용: cd backend && python -m app.rag.prebuild_lsa"""
from .embedders import LsaEmbedder
from .pipeline import load_corpus

if __name__ == "__main__":
    allc = load_corpus()
    print(LsaEmbedder.precompute([d.full_text for col in allc.values() for d in col]))
