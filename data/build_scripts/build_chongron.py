"""2022 개정 특수교육 교육과정 총론(교육부 고시 제2022-34호 [별책 1]) PDF → 검색용 조각(chongron.jsonl).

사용: python3 -I backend/data/build_chongron.py <총론.pdf>
- 쪽 단위로 텍스트를 뽑고, 제목(Ⅰ. / 1. / 가.)을 따라 문단을 묶어 300~900자 조각으로 나눈다.
- 각 조각에 쪽 번호와 가장 가까운 제목을 남겨 근거로 보여 줄 수 있게 한다.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from app.rag.text import extract_concepts  # noqa: E402

ROMAN = re.compile(r"^\s*([ⅠⅡⅢⅣⅤⅥⅦ]+)\.\s*(.+)")
NUM = re.compile(r"^\s*(\d{1,2})\.\s+(\S.{1,40})$")
GA = re.compile(r"^\s*([가-하])\.\s+(\S.{1,60})$")
PART = re.compile(r"^\s*제(\d)부\s+(.+)")


def pages(pdf: Path) -> list[str]:
    out = subprocess.run(["pdftotext", "-enc", "UTF-8", str(pdf), "-"], capture_output=True, text=True, check=True).stdout
    return out.split("\f")


def clean(s: str) -> str:
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\s*\n\s*", "\n", s)
    return s.strip()


def main(pdf: str) -> None:
    docs, buf = [], []
    part = heading = sub = ""
    buf_page = 1

    def flush(page: int):
        nonlocal buf
        text = clean(" ".join(buf))
        buf = []
        if len(text) < 80 or "···" in text:
            return
        # 너무 길면 문장 경계로 자르기
        chunks, cur = [], ""
        for sent in re.split(r"(?<=[다요\.])\s+", text):
            if len(cur) + len(sent) > 900 and len(cur) > 300:
                chunks.append(cur.strip())
                cur = ""
            cur += sent + " "
        if cur.strip():
            chunks.append(cur.strip())
        for c in chunks:
            title = " > ".join(x for x in (part, heading, sub) if x)
            level = "유치원" if "유치원" in part else "초등"
            docs.append({
                "id": f"chr-{len(docs) + 1:03d}", "title": title or "특수교육 교육과정 총론", "text": c,
                "school_level": level, "concepts": extract_concepts(c), "access_tags": [],
                "page": buf_page, "source": "2022 개정 특수교육 교육과정 총론 (교육부 고시 제2022-34호 [별책 1])",
            })

    for pno, page in enumerate(pages(Path(pdf)), start=1):
        for line in page.splitlines():
            ln = line.strip()
            if not ln or re.fullmatch(r"[-\d\s]+", ln) or ln.startswith("특수교육 교육과정 총론"):
                continue
            m = PART.match(ln)
            if m:
                flush(pno); part = f"제{m.group(1)}부 {m.group(2).strip()}"; heading = sub = ""; buf_page = pno
                continue
            m = ROMAN.match(ln)
            if m and len(ln) < 50:
                flush(pno); heading = f"{m.group(1)}. {m.group(2).strip()}"; sub = ""; buf_page = pno
                continue
            m = NUM.match(ln)
            if m and not ln.endswith(("다.", "다")):
                flush(pno); sub = f"{m.group(1)}. {m.group(2).strip()}"; buf_page = pno
                continue
            if GA.match(ln) and buf and sum(len(b) for b in buf) > 500:
                flush(pno); buf_page = pno
            if not buf:
                buf_page = pno
            buf.append(ln)
    flush(0)
    out = HERE / "chongron.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"{len(docs)} chunks -> {out}")


if __name__ == "__main__":
    main(sys.argv[1])
