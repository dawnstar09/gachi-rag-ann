"""검색 코퍼스. 교육과정 근거자료와 교육사례는 출처·신뢰도가 달라 컬렉션을 분리한다."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from .. import config


@dataclass
class Doc:
    id: str
    title: str
    text: str
    source_type: str                      # curriculum | case
    school_level: str = "초등"
    concepts: list[str] = field(default_factory=list)
    access_tags: list[str] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def full_text(self) -> str:
        return f"{self.title}. {self.text}"


def _read_jsonl(path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


@lru_cache(maxsize=1)
def load_corpus() -> dict[str, list[Doc]]:
    cur = [
        Doc(id=d["id"], title=d["title"], text=d["text"], source_type="curriculum",
            school_level=d.get("school_level", "초등"), concepts=d.get("concepts", []),
            access_tags=d.get("access_tags", []),
            meta={"source": "2022 개정 특수교육 기본교육과정 수학 (요약·재서술, 원문 대조 필요)"})
        for d in _read_jsonl(config.DATA_DIR / "curriculum.jsonl")
    ]
    cur += [
        Doc(id=d["id"], title=f"[총론 p.{d.get('page')}] {d['title']}", text=d["text"], source_type="curriculum",
            school_level=d.get("school_level", "초등"), concepts=d.get("concepts", []), access_tags=[],
            meta={"source": d.get("source"), "page": d.get("page"), "official": True})
        for d in _read_jsonl(config.DATA_DIR / "chongron.jsonl")
    ]
    cases = [
        Doc(id=d["id"], title=d["title"], text=d["text"], source_type="case",
            school_level=d.get("school_level", "초등"), concepts=d.get("concepts", []),
            access_tags=d.get("access_tags", []),
            meta={k: d.get(k) for k in ("grade", "goal_range", "mode", "teacher_adopted", "teacher_rating",
                                         "outcome", "flags", "synthetic")})
        for d in _read_jsonl(config.DATA_DIR / "cases.jsonl")
    ]
    return {"curriculum": cur, "case": cases}
