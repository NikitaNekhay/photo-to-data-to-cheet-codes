#!/usr/bin/env python3
"""
quizshot/cards.py — из questions.json делает cards.html: карточки А6 (4 на лист А4) для печати.
  python cards.py --out ./out            # вопрос + ответы, правильный подсвечен
  python cards.py --out ./out --two-sided # лицо = вопрос, оборот = ответ
Печать: открыть cards.html в браузере -> Ctrl+P -> «Печать фона» включить, поля минимальные.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

CSS = """
@page { size: A4; margin: 8mm; }
* { box-sizing: border-box; }
body { font-family: "PT Sans", Arial, sans-serif; margin: 0; color: #111; }
.sheet { display: grid; grid-template-columns: 1fr 1fr; grid-auto-rows: 138mm; gap: 0; }
.card { border: 1px dashed #bbb; padding: 7mm 7mm 6mm; overflow: hidden;
        display: flex; flex-direction: column; page-break-inside: avoid; }
.num { font-size: 9pt; color: #777; letter-spacing: .04em; margin-bottom: 3mm; }
.q { font-size: 11.5pt; font-weight: 700; line-height: 1.28; margin-bottom: 4mm; }
ol { margin: 0; padding-left: 6mm; font-size: 10pt; line-height: 1.3; }
li { margin-bottom: 2.2mm; padding: 1mm 1.5mm; border-radius: 2px; }
li.correct { background: #d7f0d2; font-weight: 700; }
li.chosen { text-decoration: line-through; color: #999; }
.answer { margin-top: auto; font-size: 10pt; border-top: 1px solid #ddd; padding-top: 2.5mm; }
.answer b { color: #1a7a2e; }
.warn { font-size: 8pt; color: #b45309; margin-top: 2mm; }
.back .q { font-size: 10pt; font-weight: 400; color: #666; }
@media print { .card { border-color: #e5e5e5; } }
"""


def card(q: dict, mode: str) -> str:
    num = f"№ {q['number'] or '?'} из {q['total'] or '?'}"
    correct = next((o for o in q["options"] if o["is_correct"]), None)
    if mode == "back":
        body = (f"<div class='q'>{html.escape((q['text'] or '')[:160])}…</div>"
                f"<div class='answer'>Правильный ответ {correct['index'] if correct else '?'}:<br>"
                f"<b>{html.escape(correct['text'] if correct else '')}</b></div>")
        return f"<div class='card back'><div class='num'>{num}</div>{body}</div>"

    lis = "".join(
        f"<li class=\"{'correct' if o['is_correct'] else ''}\">{html.escape(o['text'])}</li>"
        for o in q["options"])
    warn = f"<div class='warn'>⚠ {html.escape('; '.join(q['warnings']))}</div>" if q["warnings"] else ""
    return (f"<div class='card'><div class='num'>{num}</div>"
            f"<div class='q'>{html.escape(q['text'] or '')}</div><ol>{lis}</ol>{warn}</div>")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./out")
    ap.add_argument("--two-sided", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    qs = json.loads((out / "questions.json").read_text(encoding="utf-8"))
    qs.sort(key=lambda q: (q["number"] is None, q["number"] or 0))

    parts = []
    for i in range(0, len(qs), 4):
        page = qs[i:i + 4]
        parts.append("<div class='sheet'>" + "".join(card(q, "front") for q in page) + "</div>")
        if a.two_sided:
            mirrored = [page[j] for j in (1, 0, 3, 2) if j < len(page)]
            parts.append("<div class='sheet'>" + "".join(card(q, "back") for q in mirrored) + "</div>")

    doc = (f"<!doctype html><html lang='ru'><meta charset='utf-8'>"
           f"<title>Карточки ({len(qs)})</title><style>{CSS}</style><body>{''.join(parts)}</body></html>")
    p = out / "cards.html"
    p.write_text(doc, encoding="utf-8")
    print(f"{p} — {len(qs)} карточек")


if __name__ == "__main__":
    main()
