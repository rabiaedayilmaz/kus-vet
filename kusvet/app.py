"""KuşVet web sunucusu. Çalıştır: uvicorn app:app --port 8000"""
import logging
import time
import uuid
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from kusvet import config as C
from kusvet import logs, rag, store
from kusvet.http import UpstreamError
from kusvet.ratelimit import SlidingWindow

logs.setup(C.LOG_LEVEL)
log = logging.getLogger("kusvet.app")
STATIC = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="KuşVet", version="1.0.0",
    docs_url="/docs" if C.ENABLE_DOCS else None, redoc_url=None,
    openapi_url="/openapi.json" if C.ENABLE_DOCS else None,
)
app.add_middleware(GZipMiddleware, minimum_size=1024)
if C.ALLOWED_HOSTS != ["*"]:
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=C.ALLOWED_HOSTS)

per_min = SlidingWindow(C.RATE_LIMIT_PER_MIN, 60)
per_day = SlidingWindow(C.RATE_LIMIT_PER_DAY, 86400)
global_min = SlidingWindow(C.GLOBAL_LIMIT_PER_MIN, 60)

CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data: https://edge.sitecorecloud.io; "
       "connect-src 'self'; base-uri 'none'; form-action 'self'; "
       "frame-ancestors " + (C.FRAME_ANCESTORS or "'none'"))
SEC_HEADERS = {
    "Content-Security-Policy": CSP,
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
    "Strict-Transport-Security": "max-age=31536000; includeSubDomains",
    "Cross-Origin-Opener-Policy": "same-origin",
}
if not C.FRAME_ANCESTORS:
    SEC_HEADERS["X-Frame-Options"] = "DENY"
MAX_BODY = 16 * 1024


def client_ip(req: Request) -> str:
    if C.PROXY_HOPS > 0:
        xff = [p.strip() for p in req.headers.get("x-forwarded-for", "").split(",") if p.strip()]
        if xff:
            return xff[-min(C.PROXY_HOPS, len(xff))]
    return req.client.host if req.client else "unknown"


def err(status: int, msg: str, rid: str, **headers) -> JSONResponse:
    return JSONResponse({"error": msg, "request_id": rid}, status_code=status, headers=headers)


@app.middleware("http")
async def middleware(req: Request, call_next):
    rid = req.headers.get("x-request-id", "")[:64] or uuid.uuid4().hex[:16]
    req.state.rid = rid
    t0 = time.perf_counter()
    if int(req.headers.get("content-length") or 0) > MAX_BODY:
        resp = err(413, msg("big", req), rid)
    else:
        try:
            resp = await call_next(req)
        except Exception:
            log.exception("beklenmeyen hata", extra={"request_id": rid})
            resp = err(500, msg("boom", req), rid)
    resp.headers.update(SEC_HEADERS)
    resp.headers["X-Request-ID"] = rid
    if req.url.path not in ("/healthz",):
        log.info("http", extra={"event": "http", "method": req.method, "path": req.url.path,
                                "status": resp.status_code, "request_id": rid,
                                "ms": int((time.perf_counter() - t0) * 1000)})
    return resp


@app.exception_handler(RequestValidationError)
async def validation_error(req: Request, exc: RequestValidationError):
    return err(422, msg("len", req), getattr(req.state, "rid", ""))


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=C.MAX_QUESTION_CHARS)
    lang: Literal["tr", "en"] = "tr"


ERR = {
    "big": ("İstek çok büyük.", "Request is too large."),
    "boom": ("Beklenmeyen bir hata oluştu.", "An unexpected error occurred."),
    "len": (f"Soru 3 ile {C.MAX_QUESTION_CHARS} karakter arasında olmalı.",
            f"The question must be between 3 and {C.MAX_QUESTION_CHARS} characters."),
    "rate": ("Çok fazla soru gönderdiniz. Lütfen biraz sonra tekrar deneyin.",
             "You have sent too many questions. Please try again a little later."),
    "empty": ("Lütfen bir soru yazın.", "Please type a question."),
    "down": ("Hizmet şu an yanıt veremiyor. Lütfen birkaç dakika sonra tekrar deneyin.",
             "The service can't respond right now. Please try again in a few minutes."),
}


def msg(key: str, req: Request, lang: str | None = None) -> str:
    """Hata metni dili: gövdedeki lang, yoksa X-Lang başlığı; varsayılan Türkçe."""
    lang = lang or req.headers.get("x-lang", "tr")
    return ERR[key][1 if lang == "en" else 0]


@app.post("/api/ask")
async def ask(body: Question, req: Request):
    rid = req.state.rid
    ip = client_ip(req)
    for lim, scope in ((global_min, "*"), (per_min, ip), (per_day, ip)):
        if wait := lim.hit(scope):
            return err(429, msg("rate", req, body.lang), rid, **{"Retry-After": str(int(wait))})
    if not body.question.strip():
        return err(422, msg("empty", req, body.lang), rid)
    try:
        res = await run_in_threadpool(rag.ask, body.question, body.lang)
    except UpstreamError as e:
        log.error("upstream", extra={"request_id": rid, "service": e.service,
                                     "status": e.status, "detail": str(e)})
        return err(503, msg("down", req, body.lang), rid, **{"Retry-After": "30"})
    return JSONResponse(res, headers={"Cache-Control": "no-store"})


# Eski istemciler için geriye dönük uyumluluk
app.add_api_route("/ask", ask, methods=["POST"], include_in_schema=False)


@app.get("/healthz")
def healthz():
    return {"ok": True}


_ready = {"t": 0.0, "body": None}


@app.get("/readyz")
def readyz():
    if missing := C.missing_settings():
        return JSONResponse({"ok": False, "missing": missing}, status_code=503)
    if time.time() - _ready["t"] > 60:
        try:
            def count(index):
                ns = store.stats(index).get("namespaces", {}).get(C.PINECONE_NAMESPACE) or {}
                return ns.get("vectorCount", 0)
            n = count(C.PINECONE_INDEX)
            b = count(C.BACKUP_INDEX) if C.BACKUP_INDEX else None
            _ready["body"] = {"ok": n > 0, "vectors": n, "backup_vectors": b,
                              "model": C.LLM_MODEL, "fallback_models": C.FALLBACK_MODELS}
        except UpstreamError as e:
            _ready["body"] = {"ok": False, "error": f"pinecone {e.status}"}
        _ready["t"] = time.time()
    body = _ready["body"]
    return JSONResponse(body, status_code=200 if body["ok"] else 503)


app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/robots.txt", include_in_schema=False)
def robots():
    return FileResponse(STATIC / "robots.txt", media_type="text/plain")
