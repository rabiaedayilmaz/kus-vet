"""Gemini ve Pinecone için ortak HTTP istemcisi: zaman aşımı + yeniden deneme."""
import logging
import random
import re
import time

import httpx

log = logging.getLogger("kusvet.http")

RETRY_STATUS = {408, 429, 500, 502, 503, 504}

_client: httpx.Client | None = None


class UpstreamError(RuntimeError):
    """Dış servis (Gemini/Pinecone) hatası. Mesajda gizli bilgi bulunmaz."""

    def __init__(self, service: str, status: int | None, detail: str = ""):
        self.service, self.status = service, status
        super().__init__(f"{service} hatası (status={status}) {detail[:300]}")


def client() -> httpx.Client:
    global _client
    if _client is None:
        _client = httpx.Client(
            timeout=httpx.Timeout(30.0, connect=10.0),
            limits=httpx.Limits(max_connections=50, max_keepalive_connections=20),
        )
    return _client


def _retry_after(r: httpx.Response) -> float | None:
    """Retry-After başlığı veya Google RetryInfo.retryDelay ("37s") değeri."""
    h = r.headers.get("retry-after")
    if h and h.replace(".", "", 1).isdigit():
        return float(h)
    m = re.search(r'"retryDelay":\s*"(\d+(?:\.\d+)?)s"', r.text)
    return float(m.group(1)) if m else None


def request(service: str, method: str, url: str, *, headers: dict, json=None,
            timeout: float | None = None, retries: int = 4, ok=(200, 201, 202),
            max_wait: float = 20.0, retry_timeouts: bool = True) -> httpx.Response:
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            r = client().request(method, url, headers=headers, json=json,
                                 timeout=timeout or httpx.USE_CLIENT_DEFAULT)
        except httpx.TransportError as e:
            last = UpstreamError(service, None, type(e).__name__)
            if isinstance(e, httpx.TimeoutException) and not retry_timeouts:
                raise last from e
            hint = None
        else:
            if r.status_code in ok:
                return r
            last = UpstreamError(service, r.status_code, r.text)
            if r.status_code not in RETRY_STATUS:
                raise last
            hint = _retry_after(r)
        if attempt < retries:
            if hint is not None and hint > max_wait:
                break  # servis bu çağrı için çok uzun bekleme istiyor: hemen hata ver
            base = hint if hint is not None else min(max_wait, 2 ** attempt)
            wait = base + random.random()
            log.warning("%s yeniden deneniyor (%s) %.1fs sonra", service, last, wait)
            time.sleep(wait)
    assert last is not None
    raise last
