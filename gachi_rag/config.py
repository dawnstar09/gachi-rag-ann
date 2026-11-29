"""환경 설정.

키나 모델이 없으면 폴백으로 동작한다. 무엇으로 동작 중인지는 GET /api/v1/status 로 확인한다.
"""
from __future__ import annotations

import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except ImportError:  # dotenv 없이도 동작
    pass

BACKEND_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BACKEND_DIR / "data"
STORE_DIR = Path(os.getenv("GACHI_STORE_DIR", BACKEND_DIR / "store"))

# LLM
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-large")

# 저장소: firestore | json
# FIREBASE_CREDENTIALS: 서비스 계정 JSON 경로 또는 JSON 문자열 (Render 등 환경변수용)
_fb_cred = os.getenv("FIREBASE_CREDENTIALS", "").strip()
FIREBASE_CREDENTIALS: str | dict | None = None
if _fb_cred:
    if _fb_cred.startswith("{"):
        # JSON 문자열인 경우 (Render 환경변수)
        import json as _json
        try:
            FIREBASE_CREDENTIALS = _json.loads(_fb_cred)
        except _json.JSONDecodeError:
            print("[gachi] FIREBASE_CREDENTIALS JSON 파싱 실패")
    elif not Path(_fb_cred).is_absolute():
        # 상대 경로는 backend 폴더 기준 (예: firebase-key.json)
        FIREBASE_CREDENTIALS = str(BACKEND_DIR / _fb_cred)
    else:
        FIREBASE_CREDENTIALS = _fb_cred
if not FIREBASE_CREDENTIALS and (BACKEND_DIR / "firebase-key.json").exists():
    # .env에 경로가 없어도 backend/firebase-key.json 이 있으면 Firestore 사용
    FIREBASE_CREDENTIALS = str(BACKEND_DIR / "firebase-key.json")
STORE_BACKEND = os.getenv("GACHI_STORE", "firestore" if FIREBASE_CREDENTIALS else "json")
# Firestore 앞 메모리 캐시+뒤쓰기(store.CachedStore). 끄려면 GACHI_STORE_CACHE=0
STORE_CACHE = os.getenv("GACHI_STORE_CACHE", "1") != "0"

# 검색
# tfidf | bge-m3 | kure | e5 | openai
EMBEDDER = os.getenv("GACHI_EMBEDDER", "tfidf")
# none | bge-reranker-v2-m3 | ko-reranker 또는 HF 모델 이름
RERANKER = os.getenv("GACHI_RERANKER", "none")
# bm25 | bge-m3
SPARSE = os.getenv("GACHI_SPARSE", "bm25")
USE_QUERY_REWRITE = os.getenv("GACHI_QUERY_REWRITE", "1") == "1"
USE_RULES = os.getenv("GACHI_RULES", "1") == "1"

CORS_ORIGINS = [o.strip() for o in os.getenv("GACHI_CORS", "http://localhost:3000").split(",") if o.strip()]


def llm_enabled() -> bool:
    return bool(OPENAI_API_KEY)

# 로그인 필수 여부. 1(기본) = 선생님·학생 모두 로그인해야 API 사용. 0 = 예전처럼 로그인 없이(개발·시연 비상용)
SEED_DEMO = os.getenv("GACHI_SEED_DEMO", "0") == "1"  # 빈 저장소에 예시 학생 넣기(시연·테스트용)
AUTH_REQUIRED = os.getenv("GACHI_AUTH", "1") != "0"
