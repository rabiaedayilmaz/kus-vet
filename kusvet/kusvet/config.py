"""Tüm ayarlar ortam değişkenlerinden okunur.

`.env` dosyası iki yerde aranır: proje klasörü (kusvet/.env) ve repo kökü (../.env).
Gerçek ortam değişkenleri her zaman `.env` dosyasından önceliklidir.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT / ".env", ROOT.parent / ".env"):
    if _p.is_file():
        load_dotenv(_p, override=False)


def _env(name: str, default: str = "", *aliases: str) -> str:
    for n in (name, *aliases):
        v = os.getenv(n)
        if v not in (None, ""):
            return v.strip()
    return default


def _bool(name: str, default: bool) -> bool:
    return _env(name, "1" if default else "0").lower() in {"1", "true", "yes", "on"}


# ---- Yerel veri (yalnızca scrape/index adımları kullanır; sunucu kullanmaz) ----
DATA = ROOT / "data"
RAW = DATA / "raw"
CHUNKS = DATA / "chunks.jsonl"

# ---- Kaynak ----
BASE = "https://www.msdvetmanual.com"
PARENT = BASE + "/exotic-and-laboratory-animals/pet-birds"
PAGES = [
    "overview-of-pet-birds", "management-of-pet-birds",
    "bacterial-diseases-of-pet-birds", "mycotic-diseases-of-pet-birds",
    "parasitic-diseases-of-pet-birds", "viral-diseases-of-pet-birds",
    "pediatric-diseases-of-pet-birds", "geriatric-diseases-of-pet-birds",
    "neoplastic-diseases-of-pet-birds", "nutritional-diseases-of-pet-birds",
    "reproductive-diseases-of-pet-birds", "toxicoses-of-pet-birds",
    "traumatic-injury-of-pet-birds", "miscellaneous-diseases-of-pet-birds",
]
SKIP_SECTIONS = {"for more information", "multimedia"}
CONTACT = _env("CONTACT")
DELAY = 2.0  # sayfalar arası bekleme (sn)

# ---- Gemini ----
GEMINI_API_KEY = _env("GEMINI_API_KEY", "", "KUS-VET-KEY", "KUS_VET_KEY", "GOOGLE_API_KEY")
GEMINI_BASE_URL = _env("GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta")
LLM_MODEL = _env("LLM_MODEL", "gemini-3.5-flash")
# Ana model yoğunluk (503) / kota / zaman aşımı verirse sırayla denenen diğer Gemini modelleri.
GEMINI_FALLBACK_MODELS = [m.strip() for m in _env(
    "GEMINI_FALLBACK_MODELS", "gemini-flash-lite-latest,gemini-flash-latest").split(",") if m.strip()]
EMBED_MODEL = _env("EMBED_MODEL", "gemini-embedding-001")
EMBED_DIM = int(_env("EMBED_DIM", "768"))
LLM_TIMEOUT = float(_env("LLM_TIMEOUT", "20"))
# Tüm LLM zinciri için toplam süre (sn). Aşılırsa kaynak bağlantılarıyla cevap verilir.
LLM_BUDGET = float(_env("LLM_BUDGET", "50"))
# Gemini 3 "düşünme" seviyesi (low/medium/high). Boş: model varsayılanı (yavaş).
GEMINI_THINKING_LEVEL = _env("GEMINI_THINKING_LEVEL", "low")
LLM_MAX_OUTPUT_TOKENS = int(_env("LLM_MAX_OUTPUT_TOKENS", "2048"))
# Aramadan önce soruyu hızlı bir modelle İngilizce arama sorgusuna çevir: sorulan şey +
# ait olduğu genel grup (ör. belirli bir ürün -> maruziyet/zehir grubu). Hata olursa atlanır.
QUERY_REWRITE = _bool("QUERY_REWRITE", True)
REWRITE_MODEL = _env("REWRITE_MODEL", "gemini-flash-lite-latest")
REWRITE_TIMEOUT = float(_env("REWRITE_TIMEOUT", "6"))
# Grup sorgusu her soruya kuş terimi kattığından skorları yükseltir; konu içi kararı için ayrı eşik.
# Konu dışı sorularla ölçülene kadar kapalı (1.01): karar yalnızca asıl sorunun skoruyla verilir.
REWRITE_MIN_SCORE = float(_env("REWRITE_MIN_SCORE", "1.01"))
# Yedek (e5) index için grup sorgusu eşiği ölçülmedi: varsayılanda karar yalnızca asıl sorudan.
BACKUP_REWRITE_MIN_SCORE = float(_env("BACKUP_REWRITE_MIN_SCORE", "1.01"))

# ---- Yedek LLM: OpenRouter (Gemini hata/kota durumunda) ----
OPENROUTER_API_KEY = _env("OPENROUTER_API_KEY", "", "OPEN_ROUTER_LLM_KEY")
OPENROUTER_BASE_URL = _env("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
# Sırayla denenir; biri hata/kota verirse sonrakine geçilir.
FALLBACK_MODELS = [m.strip() for m in _env(
    "FALLBACK_MODELS",
    "google/gemma-4-31b-it:free,google/gemma-4-26b-a4b-it:free,nvidia/nemotron-3.5-lightning:free",
    "FALLBACK_MODEL").split(",") if m.strip()]
APP_URL = _env("APP_URL", "")
# Nemotron gibi akıl yürüten modellerde açıkken tüm token bütçesi düşünmeye gidebiliyor.
FALLBACK_REASONING = _bool("FALLBACK_REASONING", False)
FALLBACK_TIMEOUT = float(_env("FALLBACK_TIMEOUT", "40"))  # OpenRouter HTTP-Referer başlığı (opsiyonel)

# ---- Pinecone ----
PINECONE_API_KEY = _env("PINECONE_API_KEY")
PINECONE_INDEX = _env("PINECONE_INDEX", "kusvet")
PINECONE_NAMESPACE = _env("PINECONE_NAMESPACE", "msd-pet-birds")
PINECONE_CLOUD = _env("PINECONE_CLOUD", "aws")
PINECONE_REGION = _env("PINECONE_REGION", "us-east-1")
PINECONE_HOST = _env("PINECONE_HOST")  # boşsa API'den bulunur
# Yedek retrieval: Gemini embedding hata/kota verirse Pinecone'un barındırdığı model kullanılır.
BACKUP_INDEX = _env("BACKUP_INDEX", "kusvet-e5")  # boş: yedek kapalı
BACKUP_EMBED_MODEL = _env("BACKUP_EMBED_MODEL", "multilingual-e5-large")
BACKUP_DIM = int(_env("BACKUP_DIM", "1024"))

# ---- Retrieval ----
TOP_K = int(_env("TOP_K", "5"))
# Cosine benzerliği (yüksek = daha yakın). Bunun altındaki parçalar bağlama girmez.
MIN_SCORE = float(_env("MIN_SCORE", "0.62"))
BACKUP_MIN_SCORE = float(_env("BACKUP_MIN_SCORE", "0.74"))  # e5 skorları daha yüksek çıkar

# ---- Sunucu ----
MAX_QUESTION_CHARS = int(_env("MAX_QUESTION_CHARS", "1000"))
RATE_LIMIT_PER_MIN = int(_env("RATE_LIMIT_PER_MIN", "8"))
RATE_LIMIT_PER_DAY = int(_env("RATE_LIMIT_PER_DAY", "100"))
GLOBAL_LIMIT_PER_MIN = int(_env("GLOBAL_LIMIT_PER_MIN", "120"))
CACHE_TTL = int(_env("CACHE_TTL", "86400"))
CACHE_SIZE = int(_env("CACHE_SIZE", "1000"))
# İstemci IP'si: X-Forwarded-For listesinin sondan PROXY_HOPS'uncu elemanı.
# Cloud Run / tek reverse proxy: 1. Önünde ek bir yük dengeleyici varsa: 2.
# Doğrudan internete açık (proxy yok): 0 -> soket adresi kullanılır.
PROXY_HOPS = int(_env("PROXY_HOPS", "1"))
# KVKK: varsayılan olarak soru metni loglanmaz; yalnızca istatistik loglanır.
LOG_QUESTIONS = _bool("LOG_QUESTIONS", True)  # soru + cevap logu
LOG_LEVEL = _env("LOG_LEVEL", "INFO")
ALLOWED_HOSTS = [h.strip() for h in _env("ALLOWED_HOSTS", "*").split(",") if h.strip()]
ENABLE_DOCS = _bool("ENABLE_DOCS", False)
# Sayfayı iframe içinde gösterebilecek kökenler (CSP frame-ancestors). Boş: hiçbiri.
# Hugging Face Spaces sayfası uygulamayı iframe ile gösterir: https://huggingface.co
FRAME_ANCESTORS = _env("FRAME_ANCESTORS", "").strip()


def missing_settings() -> list[str]:
    return [n for n, v in (("GEMINI_API_KEY", GEMINI_API_KEY),
                           ("PINECONE_API_KEY", PINECONE_API_KEY)) if not v]
