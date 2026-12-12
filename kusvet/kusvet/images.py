"""Kaynak sayfalardaki konu görselleri: üretim ve çalışma anında bölüme göre eşleme.

Üret: python -m kusvet.images   (data/raw altındaki kayıtlı HTML'den; siteye gitmez)
Başlık ve açıklamalar bir kez Gemini ile Türkçeye çevrilir ve kusvet/images.json
dosyasına yazılır (imaja girer). Daha önce çevrilmiş görseller yeniden çevrilmez.
Görseller kopyalanmaz: MSD'nin kendi adresinden, emeği geçenle birlikte gösterilir.
"""
import json
import re
from functools import lru_cache
from pathlib import Path

from . import config as C

FILE = Path(__file__).with_name("images.json")
MAX_PER_ANSWER = 2

TRANSLATE = """Aşağıdaki JSON listesi kuş hastalıklarıyla ilgili veteriner kitabındaki fotoğrafların
İngilizce başlık ve açıklamalarıdır. Her öğe için şunları üret:
- title_tr: Halkın anlayacağı kısa Türkçe başlık (en fazla 8 kelime). Hastalığın yaygın Türkçe adını
  kullan; kuş türünü Türkçe yaz (budgerigar/parakeet: muhabbet kuşu, cockatiel: sultan papağanı,
  cockatoo: kakadu, macaw: ara papağanı, conure: konur, Amazon parrot: amazon papağanı, canary: kanarya).
- caption_tr: Açıklamanın sade Türkçe özeti, en fazla 2 kısa cümle; açıklama yoksa boş bırak.
  İlaç adı veya doz yazma.
- sensitive: Fotoğraf otopsi/iç organ, açık yara, ameliyat ya da tümör içeriyorsa true; canlı kuşun
  dış görünüşü, mikroskop, röntgen/tomografi veya çizimse false.
Yalnızca girdiyle aynı sırada ve aynı uzunlukta bir JSON listesi döndür:
[{"title_tr": "...", "caption_tr": "...", "sensitive": false}, ...]"""


def _tidy(s: str) -> str:
    """İtalik etiketlerden kalan boşlukları düzelt: 'Giardia psittaci , Gram' -> 'Giardia psittaci, Gram'."""
    return re.sub(r"\(\s+", "(", re.sub(r"\s+([,.;:)])", r"\1", s)).strip()


def credit_name(credit: str) -> str:
    """'Courtesy of Dr. Louise Bauck.' -> 'Dr. Louise Bauck'"""
    s = re.sub(r"^(courtesy of|illustration by)\s+", "", credit.strip(), flags=re.I)
    return re.sub(r"^the\s+", "", s, flags=re.I).rstrip(" .")


def translate(items: list[dict]) -> list[dict]:
    from . import gemini
    src = [{"title": i["title"], "caption": i["caption"]} for i in items]
    raw = gemini.generate(TRANSLATE, json.dumps(src, ensure_ascii=False), temperature=0,
                          timeout=120)
    raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    out = json.loads(raw)
    if not isinstance(out, list) or len(out) != len(items):
        raise ValueError(f"çeviri uzunluğu uyuşmuyor: {len(out)} != {len(items)}")
    return out


def build() -> None:
    from .scrape import images
    old = {i["src"]: i for i in load_all()}
    found = []
    for slug in C.PAGES:
        path = C.RAW / f"{slug}.html"
        if not path.is_file():
            print("kayıt yok, atlandı:", path)
            continue
        for im in images(path.read_text(encoding="utf-8"), f"{C.PARENT}/{slug}"):
            im["title"], im["caption"] = _tidy(im["title"]), _tidy(im["caption"])
            im["credit"] = credit_name(im["credit"])
            found.append(im)
    todo = [i for i in found if "title_tr" not in old.get(i["src"], {})]
    for i in range(0, len(todo), 25):
        part = todo[i:i + 25]
        for im, tr in zip(part, translate(part)):
            im.update(title_tr=tr["title_tr"].strip(), caption_tr=tr.get("caption_tr", "").strip(),
                      sensitive=bool(tr.get("sensitive")))
    for im in found:
        prev = old.get(im["src"])
        if prev and "title_tr" not in im:
            im.update({k: prev[k] for k in ("title_tr", "caption_tr", "sensitive")})
    FILE.write_text(json.dumps(found, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(found)} görsel ({len(todo)} yeni çeviri) -> {FILE}")


@lru_cache(maxsize=1)
def _by_section() -> dict[tuple[str, str], list[dict]]:
    out: dict[tuple[str, str], list[dict]] = {}
    for im in load_all():
        if im.get("title_tr"):
            out.setdefault((im["page_slug"], im["section"]), []).append(im)
    return out


def load_all() -> list[dict]:
    try:
        return json.loads(FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []


def for_hits(hits: list[dict], cited: set[int], lang: str = "tr") -> list[dict]:
    """Cevapta atıf yapılan parçaların bölümlerindeki görseller (atıf sırasıyla, en fazla 2).
    Atıf yoksa görsel gösterilmez: alakasız görsel göstermektense hiç göstermemek iyi."""
    out, seen = [], set()
    for n in sorted(cited):
        if not 1 <= n <= len(hits):
            continue
        h = hits[n - 1]
        for im in _by_section().get((h.get("page_slug", ""), h.get("section", "")), []):
            if im["src"] in seen:
                continue
            seen.add(im["src"])
            tr = lang == "tr"
            out.append({"src": im["src"], "title": im["title_tr"] if tr else im["title"],
                        "caption": im.get("caption_tr", "") if tr else im.get("caption", ""),
                        "credit": im.get("credit", ""), "page": im["page"],
                        "sensitive": bool(im.get("sensitive")), "ref": n})
            if len(out) >= MAX_PER_ANSWER:
                return out
    return out


if __name__ == "__main__":
    build()
