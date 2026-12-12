"""OpenRouter (OpenAI uyumlu) yedek LLM istemcisi: FALLBACK_MODELS sırayla denenir."""
import logging
import time

from . import config as C
from .http import UpstreamError, request

log = logging.getLogger("kusvet.openrouter")


def enabled() -> bool:
    return bool(C.OPENROUTER_API_KEY and C.FALLBACK_MODELS)


def _one(model: str, system: str, user: str, temperature: float,
         timeout: float | None = None) -> str:
    headers = {"Authorization": f"Bearer {C.OPENROUTER_API_KEY}",
               "Content-Type": "application/json", "X-Title": "KusVet"}
    if C.APP_URL:
        headers["HTTP-Referer"] = C.APP_URL
    body = {"model": model, "temperature": temperature,
            "max_tokens": C.LLM_MAX_OUTPUT_TOKENS,
            "reasoning": {"enabled": C.FALLBACK_REASONING},
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}]}
    # Ücretsiz modeller sık 429 verir: beklemek yerine hemen sıradaki modele geç.
    data = request("openrouter", "POST", f"{C.OPENROUTER_BASE_URL}/chat/completions",
                   headers=headers, json=body, timeout=timeout or C.FALLBACK_TIMEOUT, retries=0,
                   retry_timeouts=False).json()
    if "error" in data:  # OpenRouter bazen 200 içinde hata döner
        raise UpstreamError("openrouter", data["error"].get("code"), str(data["error"])[:300])
    choices = data.get("choices") or []
    text = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
    if not text.strip():
        raise UpstreamError("openrouter", 200, "boş cevap")
    return text.strip()


def generate(system: str, user: str, temperature: float = 0.2,
             deadline: float | None = None) -> tuple[str, str]:
    """(metin, model). deadline: time.monotonic() üst sınırı.
    Tüm modeller başarısızsa veya süre biterse son hatayı fırlatır."""
    if not enabled():
        raise UpstreamError("openrouter", None, "OPENROUTER_API_KEY tanımlı değil")
    last: UpstreamError | None = None
    for model in C.FALLBACK_MODELS:
        left = (deadline - time.monotonic()) if deadline else C.FALLBACK_TIMEOUT
        if left < 3:
            last = last or UpstreamError("openrouter", None, "süre bitti")
            break
        try:
            return _one(model, system, user, temperature, min(C.FALLBACK_TIMEOUT, left)), model
        except UpstreamError as e:
            log.warning("yedek model başarısız", extra={"model": model, "status": e.status})
            last = e
    assert last is not None
    raise last
