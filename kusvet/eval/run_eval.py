"""Retrieval kontrolü ve MIN_SCORE ayarı. Çalıştır: python -m eval.run_eval [primary|backup] [tr|en]

- Konu içi sorular (expect dolu): beklenen sayfa ilk k sonuçta mı (hit@k) ve
  en iyi skor eşiği geçiyor mu.
- Konu dışı sorular (expect boş): en iyi skor eşiğin ALTINDA kalmalı.
Sonda iki grubu en iyi ayıran eşik önerilir.
"""
import json
import time
from pathlib import Path

import sys

from kusvet import config as C
from kusvet.rag import retrieve

# python -m eval.run_eval [primary|backup] [tr|en]
BACKEND = sys.argv[1] if len(sys.argv) > 1 else "primary"
LANG = sys.argv[2] if len(sys.argv) > 2 else "tr"
THRESH = C.BACKUP_MIN_SCORE if BACKEND == "backup" else C.MIN_SCORE
FILE = "questions.jsonl" if LANG == "tr" else f"questions_{LANG}.jsonl"

rows = [json.loads(line) for line in
        (Path(__file__).parent / FILE).open(encoding="utf-8")]
pos, neg, hit = [], [], 0
for r in rows:
    all_hits, passed, _ = retrieve(r["q"], bulk=True, backend=BACKEND)
    best = all_hits[0]["score"] if all_hits else 0.0
    slugs = [h["page_slug"] for h in all_hits]
    if r["expect"]:
        ok = any(s in slugs for s in r["expect"])
        hit += ok
        pos.append(best)
        tag = "OK  " if ok else "MISS"
    else:
        neg.append(best)
        tag = "NEG "
    flag = "" if bool(passed) == bool(r["expect"]) else "  <- eşik yanlış"
    print(f"{tag} {best:.3f} {r['q'][:60]:<60} -> {slugs[:2]}{flag}")
    time.sleep(1.0)  # ücretsiz kota

print(f"\nhit@{C.TOP_K}: {hit}/{len(pos)}")
best_t, best_acc = C.MIN_SCORE, -1.0
for t in [x / 100 for x in range(40, 96)]:
    acc = (sum(s >= t for s in pos) + sum(s < t for s in neg)) / max(1, len(pos) + len(neg))
    if acc > best_acc:
        best_t, best_acc = t, acc
print(f"konu içi skor: min={min(pos):.3f}  konu dışı skor: max={max(neg, default=0):.3f}")
name = "BACKUP_MIN_SCORE" if BACKEND == "backup" else "MIN_SCORE"
print(f"[{BACKEND}] mevcut {name}={THRESH}  önerilen≈{best_t:.2f} (doğruluk {best_acc:.0%})")
