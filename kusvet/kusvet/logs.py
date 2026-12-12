"""stdout'a tek satır JSON log (Cloud Run / Docker log toplayıcıları için)."""
import json
import logging
import sys
import time

_STD = set(vars(logging.makeLogRecord({})).keys()) | {"message", "asctime"}


class JsonFormatter(logging.Formatter):
    def format(self, r: logging.LogRecord) -> str:
        d = {"time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(r.created)),
             "severity": r.levelname, "logger": r.name, "message": r.getMessage()}
        d.update({k: v for k, v in vars(r).items() if k not in _STD})
        if r.exc_info:
            d["exc"] = self.formatException(r.exc_info)
        return json.dumps(d, ensure_ascii=False, default=str)


def setup(level: str = "INFO") -> None:
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [h]
    root.setLevel(level)
    for noisy in ("httpx", "httpcore"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # uvicorn'un kendi erişim logu yerine middleware logunu kullanıyoruz
    logging.getLogger("uvicorn.access").disabled = True
