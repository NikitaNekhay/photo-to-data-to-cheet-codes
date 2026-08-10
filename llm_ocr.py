#!/usr/bin/env python3
"""
quizshot/llm_ocr.py — точная расшифровка текста панелей через vision-LLM.

Цвета и порядок вариантов берутся из extract.py (CV = ground truth).
LLM только переписывает текст — решать, какой ответ правильный, ему не даём.

Провайдеры (ключ в переменной окружения):
  gemini    GEMINI_API_KEY      бесплатный тариф Google AI Studio
  anthropic ANTHROPIC_API_KEY   платный, но дёшево на Haiku
  openai    OPENAI_API_KEY + OPENAI_BASE_URL (OpenRouter, локальный vLLM, и т.п.)

Пример:
  export GEMINI_API_KEY=...
  python llm_ocr.py --out ./out --provider gemini --model gemini-2.5-flash --rpm 12
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import requests

# Windows: если stdout уходит в файл/пайп, консоль подставляет cp1252 и падает
# на первом же кириллическом print(). Форсируем UTF-8 независимо от окружения.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")

from extract import Option, Question, export, repair_numbers

PROMPT = """На изображении — скриншот вопроса теста на русском языке.

Верни СТРОГО JSON без markdown-обёртки и без пояснений:
{{"number": int|null, "total": int|null, "question": "...", "options": ["...", "..."]}}

Правила:
- "number"/"total" — из строки «Вопрос № N из M» сверху. Если не видно — null.
- "question" — полный текст вопроса, включая перечисления «А - ...; Б - ...» если они есть.
  Не включай слова «Вопрос № N из M» и «Варианты ответа:».
- "options" — тексты вариантов ответа СВЕРХУ ВНИЗ, ровно {n} штук, без ведущих номеров «1.», «2.».
- Переписывай текст дословно, сохраняя пунктуацию. Ничего не сокращай и не додумывай.
- Цвет плашек игнорируй — он не нужен.
- Если фрагмент физически обрезан краем кадра, поставь в конце маркер [ОБРЕЗАНО].
"""


# ------------------------------------------------------------------ providers
PROXIES: dict[str, str] | None = None  # для requests; None = взять из HTTPS_PROXY/HTTP_PROXY


def setup_proxy(proxy: str | None):
    """--proxy http://host:port | socks5://host:port (для socks нужен pysocks).

    Ходим через requests/urllib3, а не через urllib.request: их SOCKS-слой (PySocks)
    нормально держит keep-alive и большие POST с картинкой. Голый urllib.request с
    monkey-patched socket.socket рвёт такие запросы ("remote end closed connection
    without response") — это баг связки urllib+pysocks на больших телах, а не
    блокировка Groq по стране/IP.
    """
    global PROXIES
    if not proxy:
        return
    if proxy.startswith("socks"):
        try:
            import socks  # noqa: F401  (pip install pysocks) — проверяем, что есть
        except ImportError:
            sys.exit("для socks-прокси нужен pysocks:  pip install pysocks")
        # без "h" DNS резолвится локально — а без VPN api.groq.com локально
        # не резолвится (getaddrinfo failed). Резолвим на стороне прокси.
        if proxy.startswith("socks5://"):
            proxy = "socks5h://" + proxy[len("socks5://"):]
        elif proxy.startswith("socks4://"):
            proxy = "socks4a://" + proxy[len("socks4://"):]
    PROXIES = {"http": proxy, "https": proxy}
    print(f"через {proxy}")


def load_dotenv(path: Path = Path(".env")):
    """Ключи из .env рядом со скриптом, чтобы не светить их в командах и истории консоли."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


class RateLimited(Exception):
    def __init__(self, retry_after: float):
        self.retry_after = retry_after


def _post(url: str, payload: dict, headers: dict, timeout: int = 180) -> dict:
    r = requests.post(url, data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json", **headers},
                      proxies=PROXIES, timeout=timeout)
    if r.status_code == 429:
        raise RateLimited(float(r.headers.get("retry-after") or 20))
    r.raise_for_status()
    return r.json()


def call_groq(b64: str, prompt: str, model: str):
    """GroqCloud, OpenAI-совместимый endpoint. Единственная vision-модель — qwen/qwen3.6-27b."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": prompt}]}],
        # non-thinking: иначе рассуждения съедают TPM бесплатного тарифа
        "reasoning_effort": "none",
        "reasoning_format": "hidden",
        "temperature": 0.2,
        "top_p": 0.8,
        # presence_penalty НЕ ставить: в тесте много почти одинаковых формулировок,
        # штраф за повтор токенов начинает искажать дословную расшифровку
        "presence_penalty": 0,
        "max_completion_tokens": 1600,
        "response_format": {"type": "json_object"},
    }
    d = _post("https://api.groq.com/openai/v1/chat/completions", payload,
              {"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"})
    return d["choices"][0]["message"]["content"], d.get("usage", {})


def call_gemini(b64: str, prompt: str, model: str) -> str:
    key = os.environ["GEMINI_API_KEY"]
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    payload = {
        "contents": [{"parts": [{"inline_data": {"mime_type": "image/png", "data": b64}},
                                {"text": prompt}]}],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 2048,
                             "responseMimeType": "application/json"},
    }
    d = _post(url, payload, {})
    return d["candidates"][0]["content"]["parts"][0]["text"], d.get("usageMetadata", {})


def call_anthropic(b64: str, prompt: str, model: str) -> str:
    payload = {
        "model": model, "max_tokens": 2048, "temperature": 0,
        "messages": [{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
            {"type": "text", "text": prompt}]}],
    }
    d = _post("https://api.anthropic.com/v1/messages", payload,
              {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"})
    return "".join(c.get("text", "") for c in d["content"]), d.get("usage", {})


def call_openai(b64: str, prompt: str, model: str) -> str:
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    payload = {
        "model": model, "temperature": 0,
        "messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
            {"type": "text", "text": prompt}]}],
    }
    d = _post(f"{base}/chat/completions", payload,
              {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"})
    return d["choices"][0]["message"]["content"], d.get("usage", {})


PROVIDERS = {"groq": call_groq, "gemini": call_gemini,
             "anthropic": call_anthropic, "openai": call_openai}
DEFAULT_MODEL = {"groq": "qwen/qwen3.6-27b", "gemini": "gemini-2.5-flash",
                 "anthropic": "claude-haiku-4-5-20251001", "openai": "gpt-4o-mini"}

# лимиты бесплатного тарифа Groq для qwen/qwen3.6-27b (проверять на console.groq.com/settings/limits)
GROQ_FREE = {"rpm": 30, "rpd": 1000, "tpm": 8000, "tpd": 200000}


class Budget:
    """Держит TPM/TPD/RPM. Токены берутся из usage ответа, а не из оценки."""

    def __init__(self, rpm, tpm, tpd):
        self.rpm, self.tpm, self.tpd = rpm, tpm, tpd
        self.minute = []          # (ts, tokens)
        self.day_tokens = 0

    def wait(self, expect: int):
        while True:
            now = time.time()
            self.minute = [(t, n) for t, n in self.minute if now - t < 60]
            reqs = len(self.minute)
            toks = sum(n for _, n in self.minute)
            if (self.rpm and reqs >= self.rpm) or (self.tpm and toks + expect > self.tpm):
                sleep = 60 - (now - self.minute[0][0]) + 0.5
                print(f"   лимит минуты ({reqs} req / {toks} tok) — пауза {sleep:.0f}с")
                time.sleep(max(1.0, sleep))
                continue
            return

    def spend(self, tokens: int):
        self.minute.append((time.time(), tokens))
        self.day_tokens += tokens

    def day_left(self) -> int:
        return self.tpd - self.day_tokens if self.tpd else 10 ** 9


def parse_json(raw: str) -> dict:
    raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            raise
        return json.loads(m.group(0))


# ------------------------------------------------------------------ image prep
def prepare_image(path: Path, q: Question, max_width: int, crop: bool) -> str:
    """Обрезаем панель по блокам ответов и ужимаем — картинка и есть основной расход токенов."""
    try:
        import cv2
        import numpy as np
    except ImportError:
        return base64.b64encode(path.read_bytes()).decode()

    im = cv2.imread(str(path))
    if im is None:
        return base64.b64encode(path.read_bytes()).decode()
    h, w = im.shape[:2]

    boxes = [o.bbox for o in q.options if o.bbox]
    if crop and boxes:
        x1 = min(w, max(b[0] + b[2] for b in boxes) + 30)
        y1 = min(h, max(b[1] + b[3] for b in boxes) + 30)
        im = im[0:y1, 0:x1]

    if max_width and im.shape[1] > max_width:
        k = max_width / im.shape[1]
        im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".png", im)
    return base64.b64encode(buf.tobytes() if ok else path.read_bytes()).decode()


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="./out")
    ap.add_argument("--provider", default="groq", choices=list(PROVIDERS))
    ap.add_argument("--model", default=None)
    ap.add_argument("--rpm", type=float, default=0,
                    help="жёсткая пауза между запросами; для groq не нужна, там бюджет по usage")
    ap.add_argument("--max-width", type=int, default=1100,
                    help="ужать панель по ширине перед отправкой — прямая экономия токенов")
    ap.add_argument("--no-crop", action="store_true",
                    help="не обрезать панель по блокам ответов (по умолчанию обрезаем)")
    ap.add_argument("--proxy", default=None,
                    help="http://host:port или socks5://host:port (для socks нужен pysocks)")
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--force", action="store_true", help="игнорировать кэш")
    a = ap.parse_args()
    load_dotenv()
    setup_proxy(a.proxy)

    out = Path(a.out)
    cache = out / "llm_cache"
    cache.mkdir(parents=True, exist_ok=True)
    model = a.model or DEFAULT_MODEL[a.provider]
    call = PROVIDERS[a.provider]
    delay = 60.0 / a.rpm if a.rpm > 0 else 0
    budget = Budget(GROQ_FREE["rpm"], GROQ_FREE["tpm"], GROQ_FREE["tpd"]) \
        if a.provider == "groq" else Budget(0, 0, 0)
    expect = 2500        # первая оценка расхода, дальше берём фактическое среднее

    data = json.loads((out / "questions.json").read_text(encoding="utf-8"))
    questions: list[Question] = []
    for d in data:
        q = Question(**{k: v for k, v in d.items() if k != "options"})
        q.options = [Option(**o) for o in d["options"]]
        questions.append(q)

    for q in questions:
        name = f"{Path(q.source_image).stem}_p{q.panel}"
        cf = cache / f"{name}.json"
        panel = out / "panels" / f"{name}.png"
        if not panel.exists():
            q.warnings.append("панель не найдена — LLM пропущен")
            continue

        if cf.exists() and not a.force:
            res = json.loads(cf.read_text(encoding="utf-8"))
        else:
            if budget.day_left() < expect:
                print(f"\nдневной лимит токенов исчерпан — остановился на {name}. "
                      f"Запусти завтра ту же команду, кэш подхватится.")
                break
            b64 = prepare_image(panel, q, a.max_width, not a.no_crop)
            prompt = PROMPT.format(n=len(q.options))
            res = None
            for attempt in range(a.retries):
                try:
                    budget.wait(expect)
                    raw, usage = call(b64, prompt, model)
                    used = int(usage.get("total_tokens") or usage.get("totalTokenCount") or expect)
                    budget.spend(used)
                    expect = max(500, int(0.7 * expect + 0.3 * used))
                    res = parse_json(raw)
                    break
                except RateLimited as e:
                    print(f"   {name}: 429 — пауза {e.retry_after}с", file=sys.stderr)
                    time.sleep(e.retry_after + 1)
                except (requests.exceptions.RequestException,
                        urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
                    wait = min(60, 5 * 2 ** attempt)
                    print(f"   {name}: {e} — повтор через {wait}с", file=sys.stderr)
                    time.sleep(wait)
                except Exception as e:                     # мусорный JSON
                    print(f"   {name}: не разобрал ответ ({e})", file=sys.stderr)
                    time.sleep(2)
            if res is None:
                q.warnings.append("LLM не ответил — оставлен текст tesseract")
                continue
            cf.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
            if delay:
                time.sleep(delay)

        opts = [str(t).strip() for t in res.get("options", [])]
        if len(opts) != len(q.options):
            q.warnings.append(f"LLM вернул {len(opts)} вариантов, CV нашёл {len(q.options)} — сверить вручную")
            # CV не нашёл цветную плашку для лишних вариантов — не выбрасываем
            # реально распознанный текст, просто у добавленных нет цвета/корректности
            # (её никогда не решает LLM, только CV; сверка вручную остаётся в warnings)
            for i in range(len(q.options), len(opts)):
                q.options.append(Option(index=i + 1, color="gray",
                                        is_correct=False, was_chosen=False))
        for o, t in zip(q.options, opts):
            if t:
                o.text = re.sub(r"^\s*\d\s*[.)]\s*", "", t)
        if res.get("question"):
            q.text = str(res["question"]).strip()
        if res.get("number"):
            if q.number and int(res["number"]) != q.number:
                q.warnings.append(f"номер: tesseract={q.number}, LLM={res['number']} — сверить")
            q.number = int(res["number"])
        if res.get("total"):
            q.total = int(res["total"])
        if any("[ОБРЕЗАНО]" in (o.text or "") for o in q.options) or "[ОБРЕЗАНО]" in (q.text or ""):
            q.warnings.append("LLM отметил обрезанный текст")
        print(f"ok {name} № {q.number}   (за сегодня {budget.day_tokens} ток.)")

    repair_numbers(questions)
    export(questions, out)
    bad = [q for q in questions if q.warnings]
    print(f"\nготово: {len(questions)} вопросов, требуют проверки: {len(bad)}")


if __name__ == "__main__":
    main()