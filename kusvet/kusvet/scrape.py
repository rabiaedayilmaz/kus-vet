"""MSD Vet Manual > Pet Birds sayfalarını çekip başlık bazlı chunk'lara böler.
Çalıştır: python -m kusvet.scrape
Ham HTML data/raw altına kaydedilir (tekrar çekmeye gerek kalmasın)."""
import json
import re
import sys
import time
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

from .config import (BASE, CHUNKS, CONTACT, DATA, DELAY, PAGES, PARENT, RAW,
                     SKIP_SECTIONS)

UA = f"KusVetBot/0.2 (+{CONTACT})" if CONTACT else "KusVetBot/0.2"
HEAD = {"h2", "h3", "h4"}
# Sayfa içi menü / kırıntı / altbilgi gibi içerik dışı kutular
CHROME = re.compile(r"SubNav|Breadcrumb|Footer_|LeftMenu|Sidebar")


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def find_anchor(el):
    for n in [el, *el.find_all(True, limit=3), el.parent]:
        i = n.get("id") if n is not None else None
        if i:
            m = re.search(r"v\d{6,}", i)
            if m:
                return m.group(0)
    return None


def table_text(t) -> str:
    rows = []
    for tr in t.find_all("tr"):
        cells = [clean(c.get_text(" ")) for c in tr.find_all(["th", "td"])]
        if any(cells):
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def split(text: str, n: int = 1200):
    parts, cur = [], ""
    for para in text.split("\n"):
        if cur and len(cur) + len(para) > n:
            parts.append(cur)
            cur = ""
        cur += ("\n" if cur else "") + para
    if cur:
        parts.append(cur)
    return parts


def parse(html: str, url: str):
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "nav", "footer", "header",
                   "noscript", "svg", "img", "figure"]):
        t.decompose()
    root = soup.find("main") or soup.body or soup
    h1 = root.find("h1")
    title = clean(h1.get_text(" ")) if h1 else url.rsplit("/", 1)[-1]

    sec, sub, anchor, buf, blocks = "", None, None, [], []

    def flush():
        text = "\n".join(b for b in buf if b.rstrip(" .").lower() != "see also").strip()
        if len(text) >= 40 and sec.lower() not in SKIP_SECTIONS:
            blocks.append((sec, sub, anchor, text))
        buf.clear()

    for el in root.find_all(["h2", "h3", "h4", "p", "ul", "ol", "table"]):
        if el.name not in HEAD and el.find_parent(["ul", "ol", "table"]):
            continue
        if el.find_parent(class_=CHROME):
            continue
        if el.name in HEAD:
            flush()
            name = clean(el.get_text(" "))
            anchor = find_anchor(el) or anchor
            if el.name == "h2" and name.startswith("(") and sec:
                sec = f"{sec} {name}"  # "(Diğer adlar)" alt başlığı: bölüme ekle
            elif el.name == "h2":
                sec, sub = name, None
            else:
                sub = name
        elif el.name == "table":
            buf.append(table_text(el))
        else:
            t = clean(el.get_text(" "))
            if t:
                buf.append(t)
    flush()

    slug = url.rsplit("/", 1)[-1]
    out = []
    for sec_, sub_, anc, text in blocks:
        for j, part in enumerate(split(text)):
            out.append({
                "id": f"{slug}-{len(out)}",
                "page_slug": slug,
                "title": title,
                "section": sec_,
                "subsection": sub_ or "",
                "url": f"{url}#{anc}" if anc else url,
                "text": part,
            })
    return out


def main():
    """--offline: data/raw altındaki kayıtlı HTML'den yeniden chunk üret (siteye gitmez)."""
    offline = "--offline" in sys.argv
    RAW.mkdir(parents=True, exist_ok=True)
    rp = None
    if not offline:
        rp = RobotFileParser(BASE + "/robots.txt")
        try:
            rp.read()
        except Exception as e:
            print("robots.txt okunamadı, devam ediliyor:", e)
            rp = None
    chunks = []
    for slug in PAGES:
        url = f"{PARENT}/{slug}"
        path = RAW / f"{slug}.html"
        if offline:
            if not path.is_file():
                print("kayıt yok, atlandı:", path)
                continue
            html = path.read_text(encoding="utf-8")
        else:
            if rp is not None and not rp.can_fetch(UA, url):
                print("robots.txt izin vermiyor, atlandı:", url)
                continue
            r = requests.get(url, headers={"User-Agent": UA}, timeout=30)
            r.raise_for_status()
            html = r.text
            path.write_text(html, encoding="utf-8")
            time.sleep(DELAY)
        got = parse(html, url)
        print(f"{slug}: {len(got)} chunk")
        chunks += got
    if not chunks:
        sys.exit("Hiç chunk üretilmedi; site yapısı değişmiş olabilir.")
    DATA.mkdir(exist_ok=True)
    with CHUNKS.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print("Toplam:", len(chunks), "->", CHUNKS)


if __name__ == "__main__":
    main()
