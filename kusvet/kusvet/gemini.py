"""Gemini REST istemcisi: metin üretimi ve embedding."""
import math

from . import config as C
from .http import UpstreamError, request


def _headers() -> dict:
    if not C.GEMINI_API_KEY:
        raise UpstreamError("gemini", None, "GEMINI_API_KEY tanımlı değil")
    return {"Content-Type": "application/json", "x-goog-api-key": C.GEMINI_API_KEY}


def _normalize(v: list[float]) -> list[float]:
    # 3072'den küçük boyutlarda Gemini vektörleri normalize edilmiş gelmez.
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def embed(texts: list[str], task: str, titles: list[str] | None = None,
          batch: int = 100, bulk: bool = False) -> list[list[float]]:
    """task: RETRIEVAL_DOCUMENT (indeksleme) veya RETRIEVAL_QUERY (soru).
    bulk=True: toplu indeksleme; kota (429) durumunda uzun süre bekleyip yeniden dener."""
    out: list[list[float]] = []
    model = f"models/{C.EMBED_MODEL}"
    batch = max(1, min(batch, 100))  # API sınırı: istek başına 100
    retry = {"retries": 10, "max_wait": 90.0} if bulk else {"retries": 2, "max_wait": 5.0}
    for i in range(0, len(texts), batch):
        reqs = []
        for j, t in enumerate(texts[i:i + batch]):
            r = {"model": model, "content": {"parts": [{"text": t}]},
                 "taskType": task, "outputDimensionality": C.EMBED_DIM}
            if titles and task == "RETRIEVAL_DOCUMENT":
                r["title"] = titles[i + j]
            reqs.append(r)
        resp = request("gemini", "POST", f"{C.GEMINI_BASE_URL}/{model}:batchEmbedContents",
                       headers=_headers(), json={"requests": reqs}, timeout=60, **retry)
        out += [_normalize(e["values"]) for e in resp.json()["embeddings"]]
    return out


_no_thinking: set[str] = set()  # thinkingLevel desteklemeyen modeller (bir kez öğrenilir)


def generate(system: str, user: str, temperature: float = 0.2, model: str | None = None,
             timeout: float | None = None) -> str:
    model = model or C.LLM_MODEL
    timeout = timeout or C.LLM_TIMEOUT
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": temperature,
                             "maxOutputTokens": C.LLM_MAX_OUTPUT_TOKENS},
    }
    url = f"{C.GEMINI_BASE_URL}/models/{model}:generateContent"
    if C.GEMINI_THINKING_LEVEL and model not in _no_thinking:
        body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": C.GEMINI_THINKING_LEVEL}
    try:
        resp = request("gemini", "POST", url, headers=_headers(), json=body,
                       timeout=timeout, retries=1, max_wait=5.0,
                       retry_timeouts=False)
    except UpstreamError as e:
        if e.status != 400 or "thinking" not in str(e).lower() or model in _no_thinking:
            raise
        _no_thinking.add(model)
        body["generationConfig"].pop("thinkingConfig", None)
        resp = request("gemini", "POST", url, headers=_headers(), json=body,
                       timeout=timeout, retries=1, max_wait=5.0,
                       retry_timeouts=False)
    data = resp.json()
    cands = data.get("candidates") or []
    if not cands:
        reason = (data.get("promptFeedback") or {}).get("blockReason", "boş cevap")
        raise UpstreamError("gemini", 200, f"cevap yok: {reason}")
    parts = (cands[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    if not text.strip():
        raise UpstreamError("gemini", 200, f"boş metin: {cands[0].get('finishReason')}")
    return text.strip()
