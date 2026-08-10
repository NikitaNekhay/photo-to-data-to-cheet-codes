#!/usr/bin/env python3
"""
quizshot/extract.py — коллажи со скриншотами теста -> структурированные данные.

Пайплайн:
  1. режем коллаж на панели по белым разделителям (grid определяется автоматически);
  2. в каждой панели находим блоки вариантов ответа по цвету (красный/зелёный/серый);
  3. цвет = ground truth: GREEN -> правильный, RED -> выбранный неверный, gray -> прочие;
  4. OCR (tesseract rus) текста вопроса и каждого варианта;
  5. экспорт в JSON / CSV / XLSX + debug-оверлеи для ручной проверки.

Использование:
  python extract.py --in ./photos --out ./out                 # только tesseract
  python extract.py --in ./photos --out ./out --panels-only   # нарезать панели, без OCR
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, asdict, field
from pathlib import Path

import cv2
import numpy as np

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

# ----------------------------------------------------------------------------- config
GUTTER_MIN_LEVEL = 200      # яркость «белого» разделителя коллажа
GUTTER_MIN_PX = 8           # минимальная толщина разделителя
BOX_MIN_H = 28              # минимальная высота блока варианта ответа
BOX_MAX_H_FRAC = 0.35       # блок не может быть выше 35% панели
TESS_LANG = os.environ.get("QUIZSHOT_TESS_LANG", "rus")
TESSDATA = os.environ.get("TESSDATA_PREFIX")


# ----------------------------------------------------------------------------- model
@dataclass
class Option:
    index: int
    color: str              # green | red | gray
    is_correct: bool
    was_chosen: bool
    text: str = ""
    bbox: tuple = ()


@dataclass
class Question:
    source_image: str
    panel: int
    number: int | None
    total: int | None
    text: str = ""
    options: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


# ----------------------------------------------------------------------------- split
def _runs(idx: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    out, start, prev = [], None, None
    for v in idx:
        if start is None:
            start = prev = v
            continue
        if v - prev > 1:
            if prev - start + 1 >= min_len:
                out.append((start, prev))
            start = v
        prev = v
    if start is not None and prev - start + 1 >= min_len:
        out.append((start, prev))
    return out


def split_collage(img: np.ndarray) -> list[np.ndarray]:
    """Режет коллаж по сплошным светлым полосам. Работает и для 2x2, и для 2x3."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    row_gaps = _runs(np.where(g.min(axis=1) > GUTTER_MIN_LEVEL)[0], GUTTER_MIN_PX)
    col_gaps = _runs(np.where(g.min(axis=0) > GUTTER_MIN_LEVEL)[0], GUTTER_MIN_PX)

    def spans(gaps, size):
        cuts, pos = [], 0
        for a, b in gaps:
            if a > pos:
                cuts.append((pos, a))
            pos = b + 1
        if pos < size:
            cuts.append((pos, size))
        return [(a, b) for a, b in cuts if b - a > size * 0.15]

    ys = spans(row_gaps, h) or [(0, h)]
    xs = spans(col_gaps, w) or [(0, w)]
    return [img[y0:y1, x0:x1].copy() for y0, y1 in ys for x0, x1 in xs]


# ----------------------------------------------------------------------------- color
def color_masks(panel: np.ndarray):
    hsv = cv2.cvtColor(panel, cv2.COLOR_BGR2HSV)
    H, S, V = (hsv[:, :, i].astype(int) for i in range(3))
    red = ((H < 12) | (H > 168)) & (S > 110) & (V > 110)
    green = (H > 35) & (H < 90) & (S > 60) & (V > 70)
    light = (V > 130) & (S < 60)
    return red, green, light


def _largest_bbox(mask: np.ndarray, min_area: int = 3000):
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    best, best_a = None, min_area
    for k in range(1, n):
        x, y, w, h, a = stats[k]
        if a > best_a:
            best, best_a = (x, y, w, h), a
    return best


def find_option_boxes(panel: np.ndarray):
    """Якоримся на красный и зелёный блок (они всегда есть и уникальны),
    по их x-диапазону ищем остальные варианты профилем по строкам."""
    h, w = panel.shape[:2]
    red, green, light = color_masks(panel)
    rb, gb = _largest_bbox(red), _largest_bbox(green)
    anchors = [b for b in (rb, gb) if b]
    if not anchors:
        return [], red, green

    x0 = min(b[0] for b in anchors)
    x1 = max(b[0] + b[2] for b in anchors)
    pad = int((x1 - x0) * 0.05)
    xa, xb = max(0, x0 + pad), min(w, x1 - pad)
    ytop = min(b[1] for b in anchors)                 # выше первого цветного блока — вопрос

    fill = (red | green | light).astype(np.uint8)
    fill = cv2.morphologyEx(fill, cv2.MORPH_CLOSE, np.ones((3, 41), np.uint8))
    prof = fill[:, xa:xb].mean(axis=1)
    on = prof > 0.75

    boxes, start = [], None
    for y, v in enumerate(on):
        if v and start is None:
            start = y
        elif not v and start is not None:
            if y - start >= BOX_MIN_H:
                boxes.append((start, y))
            start = None
    if start is not None and h - start >= BOX_MIN_H:
        boxes.append((start, h))

    maxh = h * BOX_MAX_H_FRAC
    boxes = [(a, b) for a, b in boxes if (b - a) <= maxh and b >= ytop - 5]

    out = []
    for a, b in boxes:
        sub = (slice(a, b), slice(xa, xb))
        r, g = red[sub].mean(), green[sub].mean()
        color = "red" if r > 0.3 else "green" if g > 0.3 else "gray"
        out.append({"y0": int(a), "y1": int(b), "x0": int(x0), "x1": int(x1), "color": color})
    return out, red, green


# ----------------------------------------------------------------------------- ocr
NUM_RE = re.compile(r"Вопрос\s*[N№o#]*\s*(\d+)\s*из\s*(\d+)", re.I)


def binarize(crop: np.ndarray, scale: float = 2.0) -> np.ndarray:
    """Бинаризация по расстоянию от цвета фона в Lab.
    Работает и для тёмного текста на светлой плашке, и для белого на красной/бирюзовой."""
    im = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.int16)
    b = 6
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    bg = np.median(border, axis=0)
    d = np.sqrt(((lab - bg) ** 2).sum(axis=2))
    d = np.clip(d / max(d.max(), 1) * 255, 0, 255).astype(np.uint8)
    d = cv2.threshold(d, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return cv2.copyMakeBorder(255 - d, 25, 25, 25, 25, cv2.BORDER_CONSTANT, value=255)


def binarize_plain(crop: np.ndarray, scale: float = 3.0) -> np.ndarray:
    """Otsu + инверсия — для светлого текста на однородном фоне (шапка «Вопрос № N из M»)."""
    g = cv2.cvtColor(cv2.resize(crop, None, fx=scale, fy=scale,
                                interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (3, 3), 0)
    b = 255 - cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return cv2.copyMakeBorder(b, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=255)


def run_tesseract(img: np.ndarray, psm: int = 6, whitelist: str | None = None) -> str:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "x.png"
        cv2.imwrite(str(p), img)
        cmd = ["tesseract", str(p), "stdout", "-l", TESS_LANG, "--psm", str(psm)]
        if whitelist:
            cmd += ["-c", f"tessedit_char_whitelist={whitelist}"]
        env = dict(os.environ)
        if TESSDATA:
            env["TESSDATA_PREFIX"] = TESSDATA
        try:
            txt = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=90).stdout
        except Exception:
            return ""
    txt = re.sub(r"[ \t]+", " ", txt)
    txt = re.sub(r"-\n(?=[а-яa-z])", "", txt)
    return re.sub(r"\s*\n\s*", " ", txt).strip()


def ocr(crop: np.ndarray, mode: str = "box", psm: int = 6) -> str:
    if crop.size == 0:
        return ""
    if mode == "header":
        best = ""
        for scale in (3.0, 2.0, 4.0):
            for psm_ in (6, 7):
                t = run_tesseract(binarize_plain(crop, scale), psm=psm_)
                if NUM_RE.search(t) or re.search(r"\d{1,3}\s*из\s*\d{1,3}", t):
                    return t
                best = best or t
        return best
    return run_tesseract(binarize(crop), psm=psm)


def parse_number(header: str):
    m = NUM_RE.search(header.replace("Ne", "№").replace("№", "№"))
    if m:
        return int(m.group(1)), int(m.group(2))
    m = re.search(r"(\d{1,3})\s*из\s*(\d{1,3})", header)
    return (int(m.group(1)), int(m.group(2))) if m else (None, None)


def strip_prefix(text: str) -> str:
    """Убирает ведущий номер варианта '1.' / '2)' который иногда попадает в кроп."""
    return re.sub(r"^\s*\d\s*[.)]\s*", "", text).strip()


# ----------------------------------------------------------------------------- panel
def process_panel(panel: np.ndarray, src: str, idx: int, do_ocr: bool) -> tuple[Question, np.ndarray]:
    h, w = panel.shape[:2]
    boxes, red, green = find_option_boxes(panel)
    q = Question(source_image=src, panel=idx, number=None, total=None)

    dbg = panel.copy()
    if not boxes:
        q.warnings.append("варианты ответа не найдены")
        return q, dbg

    first_y = min(b["y0"] for b in boxes)
    header = panel[int(h * 0.02):int(h * 0.16), int(w * 0.01):int(w * 0.48)]
    qzone = panel[int(h * 0.06):max(int(h * 0.06) + 1, first_y - 55), :]

    if do_ocr:
        hdr = ocr(header, mode="header")
        q.number, q.total = parse_number(hdr)
        text = ocr(qzone)
        text = re.sub(r"^.*?Вопрос\s*№?\s*\d+\s*из\s*\d+\s*", "", text)
        q.text = re.sub(r"\s*Варианты\s+ответа\s*:?\s*$", "", text).strip()

    for i, b in enumerate(boxes, 1):
        crop = panel[b["y0"]:b["y1"], b["x0"]:b["x1"]]
        opt = Option(
            index=i,
            color=b["color"],
            is_correct=b["color"] == "green",
            was_chosen=b["color"] == "red",
            bbox=tuple(int(v) for v in (b["x0"], b["y0"], b["x1"] - b["x0"], b["y1"] - b["y0"])),
        )
        if do_ocr:
            opt.text = strip_prefix(ocr(crop))
        q.options.append(opt)
        c = {"red": (0, 0, 255), "green": (0, 200, 0), "gray": (200, 160, 0)}[b["color"]]
        cv2.rectangle(dbg, (b["x0"], b["y0"]), (b["x1"], b["y1"]), c, 4)
        cv2.putText(dbg, str(i), (b["x0"] - 45, b["y1"] - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.4, c, 3)

    greens = sum(o.is_correct for o in q.options)
    if greens != 1:
        q.warnings.append(f"зелёных блоков: {greens} (ожидается 1)")
    if len(q.options) != 4:
        q.warnings.append(f"вариантов: {len(q.options)} (ожидается 4) — возможно обрезан кадр")
    if b["y1"] >= h - 3:
        q.warnings.append("последний вариант упирается в край панели — вероятно обрезан")
    return q, dbg


def repair_numbers(questions: list[Question]):
    """Панели идут по порядку: восстанавливаем пропущенные номера от соседей."""
    total = next((q.total for q in questions if q.total), None)
    for i, q in enumerate(questions):
        if q.number:
            continue
        for j in range(i - 1, -1, -1):
            if questions[j].number:
                q.number, q.total = questions[j].number + (i - j), q.total or total
                q.warnings.append("номер восстановлен по порядку панелей — проверить")
                break
        else:
            for j in range(i + 1, len(questions)):
                if questions[j].number:
                    q.number, q.total = questions[j].number - (j - i), q.total or total
                    q.warnings.append("номер восстановлен по порядку панелей — проверить")
                    break


# ----------------------------------------------------------------------------- export
def export(questions: list[Question], out: Path):
    rows = []
    for q in questions:
        correct = next((o for o in q.options if o.is_correct), None)
        row = {
            "id": f"{Path(q.source_image).stem}_p{q.panel}",
            "source_image": q.source_image,
            "panel": q.panel,
            "number": q.number,
            "total": q.total,
            "question": q.text,
            "correct_index": correct.index if correct else "",
            "correct_text": correct.text if correct else "",
            "warnings": "; ".join(q.warnings),
        }
        for i in range(1, 7):
            o = next((x for x in q.options if x.index == i), None)
            row[f"opt{i}"] = o.text if o else ""
            row[f"opt{i}_color"] = o.color if o else ""
        rows.append(row)

    (out / "questions.json").write_text(
        json.dumps([asdict(q) for q in questions], ensure_ascii=False, indent=2), encoding="utf-8")

    with (out / "questions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["id"], delimiter=";")
        wr.writeheader()
        wr.writerows(rows)

    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Font, PatternFill
        wb = Workbook()
        ws = wb.active
        ws.title = "questions"
        heads = list(rows[0].keys()) if rows else ["id"]
        ws.append(heads)
        for c in ws[1]:
            c.font = Font(name="Arial", bold=True)
        fills = {"green": PatternFill("solid", fgColor="C6EFCE"),
                 "red": PatternFill("solid", fgColor="FFC7CE"),
                 "gray": PatternFill("solid", fgColor="EDEDED")}
        for r in rows:
            ws.append([r[h] for h in heads])
            for i in range(1, 7):
                if f"opt{i}" in heads and r.get(f"opt{i}_color"):
                    ws.cell(ws.max_row, heads.index(f"opt{i}") + 1).fill = fills[r[f"opt{i}_color"]]
        for col, wdt in zip("ABCDEFGHI", (18, 26, 7, 9, 8, 70, 8, 60, 30)):
            ws.column_dimensions[col].width = wdt
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.font = Font(name="Arial")
                c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "A2"
        wb.save(out / "questions.xlsx")
    except ImportError:
        print("openpyxl не установлен — xlsx пропущен", file=sys.stderr)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", default="./out")
    ap.add_argument("--panels-only", action="store_true")
    ap.add_argument("--no-ocr", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    (out / "panels").mkdir(parents=True, exist_ok=True)
    (out / "debug").mkdir(parents=True, exist_ok=True)

    files = sorted(p for p in Path(a.inp).iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    questions = []
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print(f"!! не читается: {f}", file=sys.stderr)
            continue
        panels = split_collage(img)
        print(f"{f.name}: панелей {len(panels)}")
        for i, p in enumerate(panels, 1):
            name = f"{f.stem}_p{i}"
            cv2.imwrite(str(out / "panels" / f"{name}.png"), p)
            if a.panels_only:
                continue
            q, dbg = process_panel(p, f.name, i, do_ocr=not a.no_ocr)
            cv2.imwrite(str(out / "debug" / f"{name}.png"), dbg)
            questions.append(q)
            if q.warnings:
                print(f"   ! {name}: {'; '.join(q.warnings)}")

    if questions:
        repair_numbers(questions)
        export(questions, out)
        bad = sum(1 for q in questions if q.warnings)
        print(f"\nвопросов: {len(questions)}, с предупреждениями: {bad}")
        print(f"файлы: {out/'questions.xlsx'}, questions.csv, questions.json")


if __name__ == "__main__":
    main()
