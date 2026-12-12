import pytest

from kusvet import gemini, openrouter, rag, store
from kusvet.http import UpstreamError

HIT = {"id": "x-0", "score": 0.8, "page_slug": "toxicoses-of-pet-birds",
       "title": "Toxicoses of Pet Birds", "section": "PTFE", "subsection": "",
       "url": "https://example.invalid/tox#v1", "text": "PTFE fumes are toxic to birds."}


@pytest.fixture
def fake(monkeypatch):
    calls = {"gen": [], "fallback": []}
    monkeypatch.setattr(gemini, "embed", lambda texts, task, **kw: [[0.1] * 4 for _ in texts])
    monkeypatch.setattr(store, "query", lambda vec, k: [dict(HIT)])
    monkeypatch.setattr(gemini, "generate",
                        lambda s, u, **k: calls["gen"].append(u) or "PTFE dumanı zehirlidir [1].")
    monkeypatch.setattr(openrouter, "generate",
                        lambda s, u, **k: calls["fallback"].append(u) or ("Yedek cevap [1].", "m"))
    return calls


def test_answer_with_sources(fake):
    r = rag.ask("Teflon tava dumanı kuşlara zarar verir mi?")
    assert r["answered"] and r["sources"][0]["refs"] == [1]
    assert r["emergency"]  # "teflon" acil kelime listesinde
    assert "KAYNAK METİNLER" in fake["gen"][0]


def test_below_threshold_skips_llm(fake, monkeypatch):
    monkeypatch.setattr(store, "query", lambda vec, k: [{**HIT, "score": 0.1}])
    r = rag.ask("Bitcoin fiyatı ne olur?")
    assert not r["answered"] and r["sources"] == [] and fake["gen"] == []


def test_declined_answer_has_no_sources(fake, monkeypatch):
    monkeypatch.setattr(gemini, "generate", lambda s, u, **k: "Kaynağımda bu konuda bilgi bulamadım.")
    r = rag.ask("Kuşum hangi renk olmalı?")
    assert not r["answered"] and r["sources"] == []


def test_fallback_when_gemini_fails(fake, monkeypatch):
    def boom(s, u, **k):
        raise UpstreamError("gemini", 429, "quota")
    monkeypatch.setattr(gemini, "generate", boom)
    r = rag.ask("Teflon kuşlar için tehlikeli mi?")
    assert r["answer"].startswith("Yedek cevap") and fake["fallback"]


def test_doses_are_redacted(fake, monkeypatch):
    monkeypatch.setattr(gemini, "generate",
                        lambda s, u, **k: "Veteriner 20 mg/kg verebilir [1]. Günde 2 damla.")
    r = rag.ask("Kuşuma hangi ilaç verilir?")
    assert "mg/kg" not in r["answer"] and "2 damla" not in r["answer"]
    assert rag.DOSE_REPLACEMENT in r["answer"]


def test_emergency_detection_turkish_case():
    assert rag.is_emergency("KUŞUM NEFES ALAMIYOR")
    assert rag.is_emergency("Kuşum KANIYOR")
    assert not rag.is_emergency("Kuşum için hangi oyuncak iyi?")


def test_cache():
    c = rag.TTLCache(2, 60)
    c.set("a", {"v": 1}); c.set("b", {"v": 2}); c.set("c", {"v": 3})
    assert c.get("a") is None and c.get("c") == {"v": 3}


def test_timeout_is_not_retried(monkeypatch):
    import httpx
    from kusvet import http
    calls = []

    class C:
        def request(self, *a, **k):
            calls.append(1)
            raise httpx.ReadTimeout("slow")
    monkeypatch.setattr(http, "client", lambda: C())
    with pytest.raises(UpstreamError):
        http.request("gemini", "POST", "https://x.invalid", headers={}, retry_timeouts=False)
    assert len(calls) == 1


def test_fallback_chain_moves_to_next_model(monkeypatch):
    from kusvet import config as C
    tried = []

    def one(model, s, u, t, timeout=None):
        tried.append(model)
        if model == "a":
            raise UpstreamError("openrouter", 429, "rate limited")
        return "ok"
    monkeypatch.setattr(C, "FALLBACK_MODELS", ["a", "b"])
    monkeypatch.setattr(openrouter, "_one", one)
    assert openrouter.generate("s", "u") == ("ok", "b") and tried == ["a", "b"]


def test_retrieval_falls_back_to_backup_index(fake, monkeypatch):
    def down(*a, **k):
        raise UpstreamError("gemini", 429, "quota")
    monkeypatch.setattr(gemini, "embed", down)
    monkeypatch.setattr(store, "embed", lambda texts, t, **k: [[0.2] * 4])
    seen = {}
    monkeypatch.setattr(store, "query",
                        lambda vec, k, index="kusvet": seen.update(index=index) or [{**HIT, "score": 0.9}])
    r = rag.ask("Teflon kuşlar için tehlikeli mi?")
    assert r["answered"] and seen["index"] == rag.C.BACKUP_INDEX


def test_all_llms_down_returns_sources(fake, monkeypatch):
    def down(*a, **k):
        raise UpstreamError("x", 503, "down")
    monkeypatch.setattr(gemini, "generate", down)
    monkeypatch.setattr(openrouter, "generate", down)
    r = rag.ask("Teflon kuşlar için tehlikeli mi?")
    assert r["degraded"] and not r["answered"] and r["sources"] and r["answer"] == rag.SOURCES_ONLY


def test_everything_down_still_answers(fake, monkeypatch):
    def down(*a, **k):
        raise UpstreamError("x", 503, "down")
    monkeypatch.setattr(gemini, "embed", down)
    monkeypatch.setattr(store, "embed", down)
    r = rag.ask("Kuşum nefes alamıyor")
    assert r["degraded"] and r["emergency"] and r["answer"] == rag.UNAVAILABLE


def test_fallback_chain_respects_deadline(monkeypatch):
    import time
    from kusvet import config as C
    monkeypatch.setattr(C, "FALLBACK_MODELS", ["a", "b"])
    monkeypatch.setattr(openrouter, "_one", lambda *a, **k: pytest.fail("çağrılmamalı"))
    with pytest.raises(UpstreamError):
        openrouter.generate("s", "u", deadline=time.monotonic() + 1)


def test_clean_answer_drops_prompt_leaks_and_english_quotes():
    from kusvet.rag import clean_answer
    t = ('Evet, insanlara bulaşabilir [1]. Bağlam [1] bilgisine göre risk vardır. '
         '[1] bağlamında "Birds should be tested and reported by the vet." denir. '
         "Kural 3'e göre doz verilemez.\n- **Belirti**: halsizlik [2].")
    out = clean_answer(t)
    assert out == "Evet, insanlara bulaşabilir [1].\n- Belirti: halsizlik [2]."


def test_clean_answer_keeps_text_if_everything_dropped():
    from kusvet.rag import clean_answer
    assert clean_answer("Bağlamda yok.") == "Bağlamda yok."


def test_next_gemini_model_tried_before_openrouter(fake, monkeypatch):
    tried = []

    def gen(s, u, model=None, **k):
        tried.append(model)
        if model == rag.C.LLM_MODEL:
            raise UpstreamError("gemini", 503, "high demand")
        return "Yedek Gemini cevabı [1]."
    monkeypatch.setattr(gemini, "generate", gen)
    r = rag.ask("Teflon kuşlar için zararlı mı?")
    assert r["answer"].startswith("Yedek Gemini") and not fake["fallback"]
    assert tried == [rag.C.LLM_MODEL, rag.C.GEMINI_FALLBACK_MODELS[0]]


def test_expand_query_glossary():
    assert "candidiasis" in rag.expand_query("Kursak mantarı nedir?")
    assert rag.expand_query("Bitcoin fiyatı?") == "Bitcoin fiyatı?"


def test_citation_lists_split():
    from kusvet.rag import clean_answer
    assert clean_answer("Olabilir [4, 5].") == "Olabilir [4][5]."


IMG = {"page_slug": "p", "section": "S", "src": "https://edge.sitecorecloud.io/x.jpg",
       "title": "T", "caption": "", "credit": "Dr. X", "page": "https://m/x",
       "title_tr": "Başlık", "caption_tr": "Açıklama", "sensitive": False}


def test_images_only_for_cited_sections(monkeypatch):
    from kusvet import images
    other = {**IMG, "section": "Z", "src": "https://edge.sitecorecloud.io/z.jpg"}
    monkeypatch.setattr(images, "load_all", lambda: [IMG, other])
    images._by_section.cache_clear()
    hits = [{"page_slug": "p", "section": "Z"}, {"page_slug": "p", "section": "S"}]
    got = images.for_hits(hits, {2})
    assert [g["src"] for g in got] == [IMG["src"]] and got[0]["ref"] == 2
    assert got[0]["title"] == "Başlık"
    assert images.for_hits(hits, set()) == []  # atıf yoksa görsel yok
    assert images.for_hits(hits, {9}) == []
    images._by_section.cache_clear()


def test_scrape_images_keeps_section_and_credit():
    from kusvet.scrape import images
    html = """<main><h2>Gout of Pet Birds</h2><p>text</p>
    <div class="TopicImage_topicImageContainer__a"><span class="TopicImage_topicImageTitle__b">Gout, budgerigar</span>
    <img src="data:image/gif;base64,AA"/><noscript><img alt="Gout" src="https://edge.sitecorecloud.io/m/gout.jpg?mw=1920"/></noscript>
    <div class="TopicImage_mediaPrintDescription__c"><p>Articular gout.</p></div>
    <div class="TopicImage_description__d"><p>Courtesy of Dr. Bob Monaco.</p></div></div></main>"""
    [im] = images(html, "https://x/misc")
    assert im["section"] == "Gout of Pet Birds" and im["title"] == "Gout, budgerigar"
    assert im["src"].startswith("https://edge.sitecorecloud.io/m/gout.jpg?")
    assert im["caption"] == "Articular gout." and im["credit"] == "Courtesy of Dr. Bob Monaco."


def test_answer_includes_images_of_cited_section(fake, monkeypatch):
    from kusvet import images
    img = {**IMG, "page_slug": HIT["page_slug"], "section": HIT["section"]}
    monkeypatch.setattr(images, "load_all", lambda: [img])
    images._by_section.cache_clear()
    r = rag.ask("Teflon dumanı muhabbet kuşuna zarar verir mi acaba?")
    assert [i["src"] for i in r["images"]] == [img["src"]]
    images._by_section.cache_clear()


def test_every_question_and_answer_is_logged(fake, monkeypatch, caplog):
    import logging
    monkeypatch.setattr(rag.C, "LOG_QUESTIONS", True)
    monkeypatch.setattr(rag, "cache", rag.TTLCache(8, 60))
    q = "Kuşum kusuyor, beni 0532 123 45 67 veya ali@ornek.com ile arayın"
    with caplog.at_level(logging.INFO, logger=rag.log.name):
        rag.ask(q)
        rag.ask(q)  # önbellekten gelen cevap da loglanır
    recs = [r for r in caplog.records if getattr(r, "event", None) == "ask"]
    assert len(recs) == 2 and [r.cached for r in recs] == [False, True]
    assert recs[0].a.startswith("PTFE dumanı") and recs[1].a == recs[0].a
    assert "0532" not in recs[0].q and "ali@" not in recs[0].q
    assert "[telefon]" in recs[0].q and "[e-posta]" in recs[0].q


def test_qa_log_can_be_disabled(monkeypatch):
    monkeypatch.setattr(rag.C, "LOG_QUESTIONS", False)
    assert rag.qa_fields("soru", {"answer": "cevap"}) == {}


def test_english_answer_uses_english_prompt_and_texts(fake):
    r = rag.ask("Can Teflon pan fumes harm my bird?", lang="en")
    assert "SOURCE TEXTS" in fake["gen"][0] and "QUESTION:" in fake["gen"][0]
    assert r["lang"] == "en" and r["disclaimer"].startswith("This information")
    assert r["emergency"] and r["emergency_message"].startswith("What you describe")


def test_english_decline_and_cache_is_per_language(fake, monkeypatch):
    monkeypatch.setattr(rag, "cache", rag.TTLCache(8, 60))
    monkeypatch.setattr(gemini, "generate",
                        lambda s, u, **k: "I could not find information on this in my source.")
    r = rag.ask("What color should my bird be?", lang="en")
    assert not r["answered"] and r["answer"] == rag.TEXT["en"]["not_covered"]
    assert rag.ask("What color should my bird be?", lang="tr")["cached"] is False


def test_english_clean_answer_keeps_english_and_drops_leaks():
    from kusvet.rag import clean_answer
    t = "Birds hide illness and should see a vet [1]. According to [2], the context says so."
    assert clean_answer(t, "en") == "Birds hide illness and should see a vet [1]."
    assert rag.redact_doses("Give 5 mg/kg.", "en") == "Give [ask your vet about dosing]."


def test_emergency_words_are_language_specific():
    assert not rag.is_emergency("Kuşumun burnu akıyor")          # "burn" İngilizce listede
    assert not rag.is_emergency("My bird's burnu", "tr")
    assert rag.is_emergency("My bird is bleeding from the beak", "en")
    assert not rag.is_emergency("What should I feed my bird?", "en")


def test_images_use_english_titles_for_en(monkeypatch):
    from kusvet import images
    monkeypatch.setattr(images, "load_all", lambda: [IMG])
    images._by_section.cache_clear()
    hits = [{"page_slug": "p", "section": "S"}]
    assert images.for_hits(hits, {1}, "en")[0]["title"] == "T"
    assert images.for_hits(hits, {1})[0]["title"] == "Başlık"
    images._by_section.cache_clear()


def test_off_topic_and_not_covered_get_distinct_messages(fake, monkeypatch):
    monkeypatch.setattr(gemini, "generate", lambda s, u, **k: "Bu soru evcil kuşlarla ilgili değil.")
    r = rag.ask("Köpeğim kusuyor ne yapayım?")
    assert not r["answered"] and r["answer"] == rag.OFF_TOPIC and not r["sources"]
    monkeypatch.setattr(gemini, "generate", lambda s, u, **k: "Kaynağımda bu konuda bilgi bulamadım.")
    assert rag.ask("Kuşumu her gün yıkamalı mıyım?")["answer"] == rag.NOT_COVERED


def test_long_answer_mentioning_missing_info_is_kept(fake, monkeypatch):
    long = ("Kaynak bu türe özel bilgi vermiyor; bu yüzden kesin bilgi bulamadım ama genel olarak "
            "küçük kuşların ömrü büyük kuşlardan daha kısadır ve iyi bakımla uzar [1].")
    monkeypatch.setattr(gemini, "generate", lambda s, u, **k: long)
    assert rag.ask("Muhabbet kuşu kaç yıl yaşar?")["answered"]


def test_prompt_handles_reversed_questions():
    assert "peletten tohuma" in rag.SYSTEM and "pellets to seeds" in rag.SYSTEM_EN


def test_retrieve_merges_rewritten_group_query(monkeypatch):
    """Dinamik gruplama: asıl soru ve LLM'in yazdığı grup sorgusu ayrı aranır, sonuçlar birleşir."""
    monkeypatch.setattr(rag.C, "QUERY_REWRITE", True)
    monkeypatch.setattr(rag.C, "MIN_SCORE", 0.62)
    monkeypatch.setattr(rag.C, "REWRITE_MIN_SCORE", 0.70)
    rag.rewrite_query.cache_clear()
    monkeypatch.setattr(rag.gemini, "generate",
                        lambda system, user, **kw: "bleach household fumes aerosols toxic")
    seen = []
    monkeypatch.setattr(rag.gemini, "embed",
                        lambda texts, task, bulk=False: seen.extend(texts) or [[0.0], [1.0]])
    by_vec = {0.0: [{"id": "a", "score": 0.55}, {"id": "b", "score": 0.50}],
              1.0: [{"id": "b", "score": 0.70}, {"id": "c", "score": 0.64}]}
    monkeypatch.setattr(rag.store, "query", lambda v, k, **kw: by_vec[v[0]])
    hits, ok, backend = rag.retrieve("odada çamaşır suyu kullandım zararlı mı")
    rag.rewrite_query.cache_clear()
    assert len(seen) == 2 and seen[1].startswith("bleach")
    assert [h["id"] for h in hits] == ["b", "c", "a"] and hits[0]["score"] == 0.70
    assert [h["id"] for h in ok] == ["b", "c"] and backend == "primary"


def test_rewrite_failure_falls_back_to_plain_query(monkeypatch):
    monkeypatch.setattr(rag.C, "QUERY_REWRITE", True)
    rag.rewrite_query.cache_clear()

    def boom(*a, **kw):
        raise rag.UpstreamError("gemini", 503, "yoğun")
    monkeypatch.setattr(rag.gemini, "generate", boom)
    assert rag.rewrite_query("kuşum hapşırıyor") is None
    rag.rewrite_query.cache_clear()


def test_prompt_answers_from_broader_group_without_fixed_examples():
    for lang, phrase in (("tr", "ait olduğu\n     genel grubu"), ("en", "broader group it belongs to")):
        assert phrase in rag.TEXT[lang]["system"]
    assert "çamaşır" not in rag.TEXT["tr"]["system"]


def test_second_look_when_model_declines_despite_hits(fake, monkeypatch):
    """Arama ilgili bölüm bulduysa ilk ret son söz değildir: ikinci bakışta cevap gelirse o gösterilir."""
    calls = []

    def gen(system, user):
        calls.append(system)
        if len(calls) == 1:
            return "Kaynağımda bu konuda bilgi bulamadım.", "m1"
        return "Kaynağım bu ürünü özel olarak anmıyor, ancak ev içi dumanlar zararlı olabilir [1].", "m2"
    monkeypatch.setattr(rag, "generate", gen)
    r = rag.ask("odada çamaşır suyu kullandım zararlı mı")
    assert r["answered"] and "dumanlar" in r["answer"]
    assert len(calls) == 2 and "EK TALİMAT" in calls[1]


def test_second_look_keeps_refusal_when_still_declined(fake, monkeypatch):
    monkeypatch.setattr(rag, "generate", lambda s, u: ("Kaynağımda bu konuda bilgi bulamadım.", "m"))
    r = rag.ask("kuşumu nasıl yıkarım")
    assert not r["answered"] and r["answer"] == rag.NOT_COVERED


def test_rewrite_scores_need_their_own_higher_threshold(monkeypatch):
    """Grup sorgusu konu dışı soruların skorunu da yükseltir: tek başına MIN_SCORE'u geçmesi yetmez."""
    monkeypatch.setattr(rag.C, "QUERY_REWRITE", True)
    monkeypatch.setattr(rag.C, "MIN_SCORE", 0.62)
    monkeypatch.setattr(rag.C, "REWRITE_MIN_SCORE", 0.70)
    rag.rewrite_query.cache_clear()
    monkeypatch.setattr(rag.gemini, "generate", lambda system, user, **kw: "cat not drinking water")
    monkeypatch.setattr(rag.gemini, "embed", lambda texts, task, bulk=False: [[0.0], [1.0]])
    scores = {0.0: 0.58, 1.0: 0.66}
    monkeypatch.setattr(rag.store, "query", lambda v, k, **kw: [{"id": str(v[0]), "score": scores[v[0]]}])
    assert rag.retrieve("kedim su içmiyor")[1] == []
    scores[1.0] = 0.72  # grup sorgusu kendi eşiğini geçerse konu içi sayılır
    rag.rewrite_query.cache_clear()
    assert [h["score"] for h in rag.retrieve("kuşum su içmiyor")[1]] == [0.72]
    rag.rewrite_query.cache_clear()
