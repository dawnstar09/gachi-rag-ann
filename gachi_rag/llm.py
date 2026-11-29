"""OpenAI 호출 래퍼. 키가 없거나 실패하면 None을 돌려주고, 호출한 쪽이 규칙 기반 폴백을 쓴다."""
from __future__ import annotations

import json
import time
from typing import Any, Optional

import httpx

from . import config

_usage = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "errors": 0, "last_error": ""}


def usage() -> dict[str, Any]:
    return dict(_usage)


def chat_json(system: str, user: str, *, temperature: float = 0.3, timeout: float = 60.0,
              model: Optional[str] = None) -> Optional[dict[str, Any]]:
    if not config.llm_enabled():
        return None
    body = {
        "model": model or config.OPENAI_MODEL,
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
    }
    for attempt in range(2):
        try:
            r = httpx.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {config.OPENAI_API_KEY}"},
                json=body,
                timeout=timeout,
            )
            r.raise_for_status()
            data = r.json()
            _usage["calls"] += 1
            u = data.get("usage") or {}
            _usage["prompt_tokens"] += u.get("prompt_tokens", 0)
            _usage["completion_tokens"] += u.get("completion_tokens", 0)
            return json.loads(data["choices"][0]["message"]["content"])
        except Exception as e:  # 네트워크·키·JSON 오류
            _usage["errors"] += 1
            _usage["last_error"] = f"{type(e).__name__}: {e}"[:300]
            time.sleep(1.0 * (attempt + 1))
    return None


def embed(texts: list[str], model: Optional[str] = None) -> Optional[list[list[float]]]:
    if not config.llm_enabled():
        return None
    out: list[list[float]] = []
    for i in range(0, len(texts), 64):
        r = httpx.post(
            "https://api.openai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {config.OPENAI_API_KEY}"},
            json={"model": model or config.OPENAI_EMBED_MODEL, "input": texts[i:i + 64]},
            timeout=60,
        )
        r.raise_for_status()
        out.extend(d["embedding"] for d in r.json()["data"])
    return out
