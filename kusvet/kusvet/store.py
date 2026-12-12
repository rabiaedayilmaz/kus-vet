"""Pinecone REST istemcisi (serverless index + barındırılan embedding)."""
import logging
import time

from . import config as C
from .http import UpstreamError, request

log = logging.getLogger("kusvet.store")

CONTROL = "https://api.pinecone.io"
API_VERSION = "2025-04"
_hosts: dict[str, str] = {C.PINECONE_INDEX: C.PINECONE_HOST} if C.PINECONE_HOST else {}


def _headers() -> dict:
    if not C.PINECONE_API_KEY:
        raise UpstreamError("pinecone", None, "PINECONE_API_KEY tanımlı değil")
    return {"Api-Key": C.PINECONE_API_KEY, "X-Pinecone-API-Version": API_VERSION,
            "Content-Type": "application/json"}


def describe_index(name: str = C.PINECONE_INDEX) -> dict | None:
    try:
        return request("pinecone", "GET", f"{CONTROL}/indexes/{name}",
                       headers=_headers(), retries=2).json()
    except UpstreamError as e:
        if e.status == 404:
            return None
        raise


def ensure_index(name: str = C.PINECONE_INDEX, dim: int = C.EMBED_DIM) -> dict:
    info = describe_index(name)
    if info is None:
        log.info("Pinecone index oluşturuluyor: %s (dim=%d)", name, dim)
        request("pinecone", "POST", f"{CONTROL}/indexes", headers=_headers(), json={
            "name": name, "dimension": dim, "metric": "cosine",
            "deletion_protection": "enabled",
            "tags": {"app": "kusvet"},
            "spec": {"serverless": {"cloud": C.PINECONE_CLOUD, "region": C.PINECONE_REGION}},
        })
    for _ in range(60):
        info = describe_index(name)
        if info and info.get("status", {}).get("ready"):
            break
        time.sleep(2)
    else:
        raise UpstreamError("pinecone", None, "index hazır olmadı")
    if info["dimension"] != dim or info["metric"] != "cosine":
        raise UpstreamError("pinecone", None,
                            f"index uyumsuz: dim={info['dimension']} metric={info['metric']}")
    _hosts[name] = info["host"]
    return info


def host(index: str = C.PINECONE_INDEX) -> str:
    if index not in _hosts:
        info = describe_index(index)
        if not info:
            raise UpstreamError("pinecone", 404, f"index yok: {index}")
        _hosts[index] = info["host"]
    return _hosts[index]


def _data(path: str, body: dict, index: str = C.PINECONE_INDEX, **kw) -> dict:
    return request("pinecone", "POST", f"https://{host(index)}{path}",
                   headers=_headers(), json=body, **kw).json()


def delete_namespace(ns: str = C.PINECONE_NAMESPACE, index: str = C.PINECONE_INDEX) -> None:
    try:
        _data("/vectors/delete", {"deleteAll": True, "namespace": ns}, index, retries=2)
    except UpstreamError as e:
        if e.status != 404:  # namespace henüz yoksa sorun değil
            raise


def upsert(vectors: list[dict], ns: str = C.PINECONE_NAMESPACE,
           index: str = C.PINECONE_INDEX) -> None:
    for i in range(0, len(vectors), 50):
        _data("/vectors/upsert", {"vectors": vectors[i:i + 50], "namespace": ns}, index)


def query(vec: list[float], k: int, ns: str = C.PINECONE_NAMESPACE,
          index: str = C.PINECONE_INDEX) -> list[dict]:
    r = _data("/query", {"vector": vec, "topK": k, "namespace": ns,
                         "includeMetadata": True, "includeValues": False},
              index, timeout=15, retries=2)
    return [{**m.get("metadata", {}), "id": m["id"], "score": m["score"]}
            for m in r.get("matches", [])]


def stats(index: str = C.PINECONE_INDEX) -> dict:
    return _data("/describe_index_stats", {}, index, timeout=10, retries=1)


def embed(texts: list[str], input_type: str, bulk: bool = False) -> list[list[float]]:
    """Pinecone barındırılan embedding (yedek). input_type: passage | query."""
    out: list[list[float]] = []
    retry = {"retries": 8, "max_wait": 60.0} if bulk else {"retries": 1, "max_wait": 3.0}
    for i in range(0, len(texts), 90):  # API sınırı: 96
        r = request("pinecone", "POST", f"{CONTROL}/embed", headers=_headers(), json={
            "model": C.BACKUP_EMBED_MODEL,
            "parameters": {"input_type": input_type, "truncate": "END"},
            "inputs": [{"text": t} for t in texts[i:i + 90]],
        }, timeout=30, **retry).json()
        out += [d["values"] for d in r["data"]]
    return out
