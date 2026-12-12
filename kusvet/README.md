---
title: KuşVet
emoji: 🦜
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 8000
pinned: false
short_description: Evcil kuş sağlığı için Türkçe RAG asistanı
---

# 🦜 KuşVet

Evcil kuş sağlığı için Türkçe RAG asistanı. Tüm cevaplar **MSD Veterinary Manual – Pet Birds**
bölümüne dayanır ve her cevapta okunacak kaynak bölümlerin bağlantıları gösterilir.

**Canlı site: https://kusvet.onrender.com/**

Kaynak: https://www.msdvetmanual.com/exotic-and-laboratory-animals/pet-birds

## Mimari
```
Veri hazırlama (bir kez / içerik güncellenince):
  scrape (14 sayfa, başlık bazlı chunk) -> Gemini embedding (gemini-embedding-001, 768d) -> Pinecone

Sunucu (FastAPI, durumsuz) — her zaman cevap verir, servisler çökerse kademeli düşer:
  Türkçe soru -> hız sınırı -> önbellek
     -> dinamik gruplama: Flash-Lite soruyu "sorulan şey + ait olduğu genel grup" İngilizce sorgusuna çevirir
     -> asıl soru ve grup sorgusu ayrı ayrı: Gemini embedding + Pinecone "kusvet"
        ──hata/kota──> Pinecone e5 embedding + "kusvet-e5"; sonuçlar birleştirilir
     -> skor eşiği (asıl sorunun skoruyla)
     -> Gemini Flash (bağlam + konu grubu ipucu) ──hata/kota/zaman aşımı──> OpenRouter yedek zinciri (Gemma 4 31B → Nemotron 3.5)
     -> model "bilgi yok" derse ikinci bakış (kaynakta ilgili ne varsa anlatması istenir)
     -> doz maskeleme -> cevap + [n] atıflı kaynak linkleri
```
- Türkçe soru, İngilizce kaynakla eşleşir (çok dilli embedding); cevap Türkçe yazılır.
- Skor `MIN_SCORE` altındaysa LLM çağrılmaz: "Kaynağımda bilgi bulamadım".
- **Kalıptan bağımsız cevap:** Kaynak sorulan şeyi adıyla anmasa da ait olduğu grubu anlatıyorsa
  (ör. çamaşır suyu → ev içi kimyasal/duman maruziyeti) cevap verilir: "Kaynağım X'ten özel olarak
  bahsetmiyor, ancak ...". Grup, sabit bir sözlükle değil her soru için LLM ile bulunur
  (`QUERY_REWRITE`, `REWRITE_MODEL`). Grup sorgusu skorları yükselttiği için konu içi/dışı kararı
  asıl sorunun skoruyla verilir; `REWRITE_MIN_SCORE` konu dışı sorularla ölçülene kadar kapalıdır (1.01).
- Arayüzde sohbet geçmişi yalnızca kullanıcının tarayıcısında saklanır (localStorage, son 20 mesaj,
  30 gün); sekme kapatılıp açılınca durur, "Yeni sohbet" ile silinir.
- Acil belirti kelimelerinde cevabın üstünde veterinere yönlendirme gösterilir.
- Doz verilmez: hem sistem talimatı hem de sayısal doz ifadelerini maskeleyen bir filtre var.
- Sunucu disk kullanmaz; vektörler Pinecone'da, loglar stdout'ta (JSON).
- **Kesintisizlik:** LLM zincirinin tamamı `LLM_BUDGET` (50 sn) ile sınırlı. Tüm LLM'ler düşerse
  bulunan MSD bölümlerinin linkleri döner; arama da düşerse veterinere yönlendiren bir mesaj döner
  (`degraded: true`, HTTP 200). Geçici hata cevapları önbelleğe alınmaz.

| Dosya | Görev |
|---|---|
| `app.py` | API, hız sınırı, güvenlik başlıkları, health/ready, statik arayüz |
| `kusvet/rag.py` | retrieval, prompt, yedek LLM, doz maskeleme, önbellek |
| `kusvet/gemini.py` · `openrouter.py` · `store.py` | Gemini, OpenRouter ve Pinecone REST istemcileri |
| `kusvet/scrape.py` · `index.py` | veri hazırlama |
| `static/` | arayüz (inline script yok, sıkı CSP) |
| `eval/` | retrieval doğruluğu ve eşik ayarı |

## Kurulum (yerel)
```bash
uv venv --python 3.11 .venv && uv pip install -p .venv -r requirements-dev.txt
cp .env.example .env          # ya da anahtarları repo kökündeki ../.env içine koy
.venv/bin/python -m kusvet.scrape            # data/raw + data/chunks.jsonl  (--offline: kayıtlı HTML'den)
.venv/bin/python -m kusvet.index             # iki Pinecone index'i oluşturur ve doldurur (--only primary|backup)
LLM_MAX_OUTPUT_TOKENS=8000 .venv/bin/python -m kusvet.images   # kusvet/images.json: bölüm görselleri + Türkçe başlık
.venv/bin/python -m eval.run_eval            # hit@k ve önerilen MIN_SCORE  (backup: BACKUP_MIN_SCORE)
.venv/bin/python -m eval.run_eval primary en # İngilizce sorularla (eval/questions_en.jsonl)
.venv/bin/python -m pytest -q                # birim/API testleri (dış servise gitmez)
.venv/bin/uvicorn app:app --port 8000        # http://localhost:8000
```
Anahtar adları: `GEMINI_API_KEY` (veya `KUS-VET-KEY`), `PINECONE_API_KEY`,
`OPENROUTER_API_KEY` (veya `OPEN_ROUTER_LLM_KEY`). Yedek modeller `FALLBACK_MODELS` ile sırayla denenir. Tüm ayarlar `.env.example` içinde.

## Üretim
### Docker
```bash
docker compose up --build -d     # ../.env ve .env dosyalarını okur
curl localhost:8000/readyz       # {"ok": true, "vectors": N, ...}
```
İmaj ~150 MB: yalnızca FastAPI + httpx (torch/model yok), root olmayan kullanıcı, salt-okunur FS,
HEALTHCHECK dahil.

### Render (ücretsiz)
Depo kökündeki `render.yaml` hazır bir Blueprint'tir:
1. https://dashboard.render.com → **New → Blueprint** → GitHub deposunu bağlayın.
2. İstenince `GEMINI_API_KEY`, `PINECONE_API_KEY`, `OPENROUTER_API_KEY` değerlerini girin → **Apply**.
3. Adres: https://kusvet.onrender.com/ (`/readyz` ile kontrol edin).

`main`'e her push'ta (`kusvet/` değiştiyse) yeniden dağıtılır. Ücretsiz plan 15 dk istek gelmezse
uyur; sonraki ilk istek ~1 dk sürer. Hız sınırı ve önbellek bellekte olduğu için uyanınca sıfırlanır.

**Loglar (Better Stack):** Render logları yalnızca 7 gün saklar (Hobby). Kalıcı log için Render log
akışı Better Stack'e bağlıdır: Better Stack → Sources → Connect source → **Render**; Render →
[Observability](https://dashboard.render.com/observability) → **Log Streams → Add Log Stream** →
`Log Endpoint: <ingesting host (-vec)>:6514`, `Token: <source token>`. Soru-cevaplar Better Stack
**Live tail**'de `ask` aranarak görülür. Token depoya yazılmaz. Kaynak bölgesi ABD (us-west):
aydınlatma metninde yurt dışına aktarım olarak belirtin.

### Hugging Face Spaces (Docker Space için PRO abonelik gerekir)
Bu README'nin başındaki YAML bloğu Space ayarıdır (`sdk: docker`, `app_port: 8000`).
Space deposunun kökü bu `kusvet/` klasörüdür; GitHub deposundan yalnızca bu klasör gönderilir:
```bash
hf repo create KULLANICI/kusvet --repo-type space --space-sdk docker --private
git remote add space https://huggingface.co/spaces/KULLANICI/kusvet   # depo kökünde, bir kez
git push space "$(git subtree split --prefix kusvet HEAD)":refs/heads/main --force
```
Space → *Settings → Variables and secrets*:
- **Secrets:** `GEMINI_API_KEY`, `PINECONE_API_KEY`, `OPENROUTER_API_KEY`
- **Variables:** `FRAME_ANCESTORS=https://huggingface.co` (Space sayfasındaki iframe için),
  `WEB_CONCURRENCY=1` (hız sınırı ve önbellek tek süreçte tutarlı kalsın)

Ücretsiz donanım (2 vCPU, 16 GB) 48 saat istek gelmezse uyur; ilk istek ~1 dk sürebilir.
Hız sınırı ve önbellek bellekte tutulduğu için yeniden başlatmada sıfırlanır.

### Google Cloud Run
```bash
gcloud run deploy kusvet --source . --region europe-west1 \
  --allow-unauthenticated --min-instances 0 --max-instances 3 --concurrency 40 \
  --set-env-vars LLM_MODEL=gemini-3.5-flash,ALLOWED_HOSTS=kusvet.example.com,PROXY_HOPS=1 \
  --set-secrets GEMINI_API_KEY=gemini-key:latest,PINECONE_API_KEY=pinecone-key:latest,OPENROUTER_API_KEY=openrouter-key:latest
```
Anahtarları env değil **Secret Manager** ile verin. `PORT` Cloud Run tarafından ayarlanır.

### Uç noktalar
| | |
|---|---|
| `POST /api/ask` | `{"question": "...", "lang": "tr"\|"en"}` (varsayılan `tr`) → `answer, answered, sources[{refs,label,url}], images, emergency, emergency_message, disclaimer, lang, cached` |
| `GET /healthz` | canlılık (dış servise gitmez) |
| `GET /readyz` | Pinecone'da vektör var mı + anahtarlar tanımlı mı (60 sn önbellekli) |

### Kontrol listesi
1. **İzin (engelleyici):** İçerik Merck & Co. telifli. Herkese açık yayından önce *Permissions* ve
   *Terms of Use* sayfalarına göre yazılı izin alın. `data/` git'e girmez.
2. **Model sürümü:** `gemini-flash-latest` takma adı Google tarafından değişebilir; üretimde sabit
   bir model adı verin ve `eval` ile doğrulayın.
3. **Kota:** Ücretsiz Gemini kotası düşük ve yavaştır (testte 8–40 sn). Aşılırsa yedekler devreye
   girer, ancak ücretsiz OpenRouter modelleri de sık 429 verir ve Türkçe kaliteleri düşüktür.
   Gerçek trafikte Gemini faturalı plana geçin.
   Eval: birincil retrieval 34/34 (eşik 0.62 konu dışını %100 ayırıyor); yedek e5 30/34.
4. **Eşik:** `MIN_SCORE` değerini `eval/run_eval.py` önerisine göre ayarlayın. Aynı eşik iki dil için de geçerli:
   TR 34/34 (konu içi min 0.664, konu dışı maks 0.600), EN 34/34 (min 0.677, maks 0.602).
   Arayüz dili (TR/EN) sağ üstten seçilir, tarayıcıda hatırlanır; `?lang=en` ile doğrudan açılır.
5. **Hız sınırı** süreç içidir; birden çok instance'ta toplam sınır ≈ ayar × instance.
   Sıkı sınır için Cloud Armor / Redis kullanın.
6. **KVKK:** Varsayılan olarak her soru ve cevap loglanır (`LOG_QUESTIONS=true`, `"event":"ask"` satırları:
   `q`, `a`, `sources`, `images`); sorudaki e-posta ve telefon numaraları loga yazılmadan maskelenir.
   Kapatmak için `LOG_QUESTIONS=false`. Loglar Render'dan Better Stack'e (ABD) akar. Yayından önce aydınlatma metni ekleyin. Sorular Google ve (yedekte) OpenRouter'a iletilir; ücretsiz OpenRouter modellerinde
   sağlayıcı istemleri saklayabilir.
7. Pinecone index'i `deletion_protection: enabled` ile oluşturulur; silmek için önce konsoldan kapatın.
8. İçerik güncellemesi: `python -m kusvet.scrape && python -m kusvet.index && python -m kusvet.images` (namespace yeniden yazılır; yalnızca yeni görseller çevrilir).
9. Görseller kopyalanmaz; MSD'nin adresinden (edge.sitecorecloud.io, CSP'de izinli), emeği geçen kişiyle ve kaynak bağlantısıyla gösterilir. Cevap yalnızca atıf yapılan bölümlerin görsellerini (en fazla 2) içerir; otopsi/tümör gibi hassas görüntüler bulanık gelir.
