"""chunks.jsonl -> embedding -> Pinecone. Çalıştır: python -m kusvet.index [--only primary|backup]

İki index doldurulur:
  primary: Gemini embedding (PINECONE_INDEX)
  backup : Pinecone barındırılan embedding (BACKUP_INDEX) — Gemini kota/hata durumunda
İdempotent: namespace temizlenir ve tüm parçalar yeniden yüklenir.
"""
import argparse
import json
import logging
import sys

from . import config as C
from . import gemini, store

META = ("page_slug", "title", "section", "subsection", "url", "text")


def doc_text(c: dict) -> str:
    head = " > ".join(x for x in [c["title"], c["section"], c["subsection"]] if x)
    return f"{head}\n{c['text']}"


def _load(index: str, dim: int, chunks: list[dict], vecs: list[list[float]]) -> None:
    store.delete_namespace(index=index)
    store.upsert([{"id": c["id"], "values": v, "metadata": {k: c[k] for k in META}}
                  for c, v in zip(chunks, vecs)], index=index)
    print(f"{len(vecs)} parça yüklendi -> {index}/{C.PINECONE_NAMESPACE}")


def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["primary", "backup"])
    args = ap.parse_args()
    if missing := C.missing_settings():
        sys.exit(f"Eksik ayar: {', '.join(missing)}")
    if not C.CHUNKS.is_file():
        sys.exit(f"{C.CHUNKS} yok. Önce: python -m kusvet.scrape")
    chunks = [json.loads(line) for line in C.CHUNKS.open(encoding="utf-8")]
    texts = [doc_text(c) for c in chunks]

    if args.only != "backup":
        info = store.ensure_index(C.PINECONE_INDEX, C.EMBED_DIM)
        print(f"Index hazır: {info['name']}")
        vecs = gemini.embed(texts, "RETRIEVAL_DOCUMENT", titles=[c["title"] for c in chunks],
                            batch=int(C._env("EMBED_BATCH", "20")), bulk=True)
        _load(C.PINECONE_INDEX, C.EMBED_DIM, chunks, vecs)

    if args.only != "primary" and C.BACKUP_INDEX:
        info = store.ensure_index(C.BACKUP_INDEX, C.BACKUP_DIM)
        print(f"Index hazır: {info['name']}")
        vecs = store.embed(texts, "passage", bulk=True)
        _load(C.BACKUP_INDEX, C.BACKUP_DIM, chunks, vecs)


if __name__ == "__main__":
    main()
