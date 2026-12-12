"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const form = $("form"), q = $("q"), btn = $("btn"), count = $("count");
  const thread = $("thread"), threadbar = $("threadbar"), clearBtn = $("clear");
  let busy = false;

  // Arayüz metinleri. Varsayılan Türkçe; seçim tarayıcıda hatırlanır, ?lang=en ile de açılır.
  const SRC = '<a href="https://www.msdvetmanual.com/exotic-and-laboratory-animals/pet-birds" ' +
    'target="_blank" rel="noopener">MSD Veterinary Manual – Pet Birds</a>, © Merck &amp; Co., Inc., Rahway, NJ, USA.';
  const I18N = {
    tr: {
      title: "KuşVet · Evcil kuş sağlığı asistanı",
      tag: "Evcil kuş sağlığı için kaynaklı Türkçe bilgi",
      intro: "<em>MSD Veterinary Manual – Pet Birds</em> içeriğine dayanır.",
      label: "Sorunuz", ask: "Sor", asking: "Aranıyor…", searching: "Kaynaklarda aranıyor…",
      placeholder: "Örn: Muhabbet kuşum kusuyor, dışkısında sindirilmemiş tohum var. Ne olabilir?",
      examples: "Örnek sorular", sources: "Kaynağı okuyun",
      chips: ["Teflon tava dumanı kuşlara zarar verir mi?", "Kuşum kendi tüylerini yoluyor, neden?",
        "Kuşu tohumdan pelete nasıl geçiririm?", "Papağan hastalığı insanlara bulaşır mı?",
        "Kuşum hapşırıyor, üşütmüş olabilir mi?", "Kuşumda kursak mantarı olabilir mi?"],
      foot1: "<strong>KuşVet veteriner hekimin yerini tutmaz.</strong> Acil bir durumda hemen kuş bakan " +
        "yani egzotik bir veterinere başvurun.",
      foot2: "Kaynak: " + SRC + " KuşVet bu kuruluşla bağlantılı değildir.",
      foot3: "Yapay zekaya kişisel bilgilerinizi (ad, telefon, adres) gizlilik için yazmayınız 🙂",
      reveal: "Hassas görüntü · Göster", photo: "Fotoğraf: ",
      err: "Bir hata oluştu, lütfen tekrar deneyin.",
      net: "Bağlantı hatası veya zaman aşımı. Lütfen tekrar deneyin.",
      saved: "Sohbetiniz yalnızca bu tarayıcıda saklanır.", clear: "Yeni sohbet",
    },
    en: {
      title: "KuşVet · Pet bird health assistant",
      tag: "Sourced information on pet bird health",
      intro: "Based on the <em>MSD Veterinary Manual – Pet Birds</em>.",
      label: "Your question", ask: "Ask", asking: "Searching…", searching: "Searching the sources…",
      placeholder: "E.g.: My budgie is vomiting and there are undigested seeds in its droppings. What could it be?",
      examples: "Example questions", sources: "Read the source",
      chips: ["Can Teflon pan fumes harm birds?", "My bird is plucking its own feathers, why?",
        "How do I switch my bird from seeds to pellets?", "Can parrot fever spread to humans?",
        "My bird is sneezing, could it have a cold?", "Could my bird have a crop yeast infection?"],
      foot1: "<strong>KuşVet does not replace a veterinarian.</strong> In an emergency, see an avian " +
        "(exotic) veterinarian right away.",
      foot2: "Source: " + SRC + " KuşVet is not affiliated with this organization.",
      foot3: "For your privacy, please don't share personal details (name, phone, address) with the AI 🙂",
      reveal: "Sensitive image · Show", photo: "Photo: ",
      err: "Something went wrong, please try again.",
      net: "Connection error or timeout. Please try again.",
      saved: "Your chat is stored only in this browser.", clear: "New chat",
    },
  };
  const stored = (() => { try { return localStorage.getItem("kusvet-lang"); } catch (_) { return null; } })();
  const fromUrl = new URLSearchParams(location.search).get("lang");
  let lang = [fromUrl, stored].find((l) => l === "tr" || l === "en") || "tr";
  const t = (k) => I18N[lang][k];

  function applyLang(next) {
    lang = next;
    try { localStorage.setItem("kusvet-lang", lang); } catch (_) { /* gizli mod */ }
    document.documentElement.lang = lang;
    document.title = t("title");
    document.querySelectorAll("[data-i18n]").forEach((e) => { e.textContent = t(e.dataset.i18n); });
    // Yalnızca yukarıdaki sabit metinler (kullanıcı girdisi değil) HTML olarak yazılır.
    document.querySelectorAll("[data-i18n-html]").forEach((e) => { e.innerHTML = t(e.dataset.i18nHtml); });
    document.querySelectorAll("[data-i18n-aria]").forEach((e) => e.setAttribute("aria-label", t(e.dataset.i18nAria)));
    q.placeholder = t("placeholder");
    document.querySelectorAll(".chip").forEach((c, i) => { c.textContent = t("chips")[i] || c.textContent; });
    document.querySelectorAll(".lang button").forEach((b) =>
      b.setAttribute("aria-pressed", String(b.dataset.lang === lang)));
  }
  document.querySelectorAll(".lang button").forEach((b) =>
    b.addEventListener("click", () => { if (b.dataset.lang !== lang) applyLang(b.dataset.lang); }));
  if (lang !== "tr") applyLang(lang);

  const updateCount = () => { count.textContent = `${q.value.length} / 1000`; };
  q.addEventListener("input", updateCount);
  q.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) form.requestSubmit();
  });
  document.querySelectorAll(".chip").forEach((c) =>
    c.addEventListener("click", () => { q.value = c.textContent; updateCount(); form.requestSubmit(); }));

  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text) e.textContent = text;
    return e;
  };

  // Cevabı güvenli biçimde (textContent ile) paragraf ve madde olarak çiz.
  function renderAnswer(box, text) {
    box.replaceChildren();
    let list = null;
    for (const raw of text.split("\n")) {
      const line = raw.trim();
      if (!line) { list = null; continue; }
      const m = line.match(/^[-*•]\s+(.*)$/);
      if (m) {
        if (!list) { list = el("ul"); box.appendChild(list); }
        list.appendChild(el("li", "", m[1].replace(/\*\*/g, "")));
      } else {
        list = null;
        box.appendChild(el("p", "", line.replace(/\*\*/g, "")));
      }
    }
  }

  // Kaynak bölümdeki fotoğraflar (MSD adresinden, emeği geçenle). Hassas olanlar bulanık gelir.
  function renderFigs(list, L) {
    const figs = el("div", "figs");
    for (const im of list) {
      if (!/^https:\/\/edge\.sitecorecloud\.io\//.test(im.src)) continue;
      const fig = el("figure", "fig" + (im.sensitive ? " blur" : ""));
      const ph = el("div", "ph");
      const img = el("img");
      img.src = im.src; img.alt = im.title; img.loading = "lazy"; img.decoding = "async";
      img.referrerPolicy = "no-referrer";
      img.addEventListener("error", () => fig.remove());
      ph.appendChild(img);
      if (im.sensitive) {
        const b = el("button", "reveal", L.reveal);
        b.type = "button";
        b.addEventListener("click", () => fig.classList.remove("blur"));
        ph.appendChild(b);
      }
      const cap = el("figcaption");
      cap.append(el("b", "", `${im.title} [${im.ref}]`));
      if (im.caption) cap.append(im.caption);
      const small = el("small", "", L.photo + (im.credit ? im.credit + " · " : ""));
      const a = el("a", "", "MSD Veterinary Manual");
      a.href = im.page; a.target = "_blank"; a.rel = "noopener";
      small.append(a);
      cap.append(small);
      fig.append(ph, cap);
      figs.appendChild(fig);
    }
    return figs.childElementCount ? figs : null;
  }

  // Bir soru-cevap kartının içini doldur. Metinler kartın kendi dilinde kalır.
  function fillCard(card, item) {
    const L = I18N[item.lang] || I18N.tr, d = item.d;
    card.replaceChildren(el("p", "qline", item.q));
    card.classList.remove("loading");
    if (item.pending) {
      card.classList.add("loading");
      card.append(el("div", "answer", L.searching));
      return;
    }
    if (d.emergency_message) {
      const al = el("div", "alert", d.emergency_message);
      al.setAttribute("role", "alert");
      card.append(al);
    }
    const ans = el("div", "answer" + (d.answered ? "" : " none"));
    renderAnswer(ans, d.answer || "");
    card.append(ans);
    const figs = renderFigs(d.images || [], L);
    if (figs) card.append(figs);
    if (d.sources && d.sources.length) {
      const box = el("div", "sources"), ol = el("ol");
      box.append(el("h2", "", L.sources), ol);
      d.sources.forEach((s) => {
        const li = el("li"), a = el("a", "", s.label);
        a.href = s.url; a.target = "_blank"; a.rel = "noopener";
        li.append(el("span", "ref", s.refs.map((n) => `[${n}]`).join("")), " ", a);
        ol.appendChild(li);
      });
      card.append(box);
    }
    card.append(el("p", "disclaimer", d.disclaimer || ""));
  }

  // Sohbet geçmişi: sekme kapatılıp açılınca da durur (localStorage, yalnızca bu tarayıcıda).
  const KEY = "kusvet-chat", MAX_ITEMS = 20, MAX_AGE = 30 * 24 * 3600 * 1000;
  const keep = (d) => ({
    answer: d.answer, answered: d.answered, emergency_message: d.emergency_message || null,
    disclaimer: d.disclaimer || "", sources: d.sources || [], images: d.images || [],
  });
  let history = (() => {
    try {
      const v = JSON.parse(localStorage.getItem(KEY) || "[]");
      return Array.isArray(v) ? v.filter((x) => x && x.q && x.d && Date.now() - (x.ts || 0) < MAX_AGE) : [];
    } catch (_) { return []; }
  })();
  const save = () => {
    try { localStorage.setItem(KEY, JSON.stringify(history.slice(0, MAX_ITEMS))); } catch (_) { /* gizli mod/dolu */ }
  };
  const syncBar = () => { threadbar.hidden = !thread.childElementCount; };

  function addCard(item) {
    const card = el("section", "result");
    fillCard(card, item);
    thread.prepend(card); // en yeni en üstte, formun hemen altında
    syncBar();
    return card;
  }
  history.slice().reverse().forEach(addCard);
  save();

  clearBtn.addEventListener("click", () => {
    if (busy) return;
    history = []; save();
    thread.replaceChildren(); syncBar();
    q.focus();
  });

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const question = q.value.trim();
    if (busy || question.length < 3) { q.focus(); return; }
    busy = true; btn.disabled = true; btn.textContent = t("asking");
    const askLang = lang;
    const card = addCard({ q: question, lang: askLang, pending: true });
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 90000);
    let d = null, err = null;
    try {
      const r = await fetch("/api/ask", {
        method: "POST", headers: { "Content-Type": "application/json", "X-Lang": askLang },
        body: JSON.stringify({ question, lang: askLang }), signal: ctl.signal,
      });
      const body = await r.json().catch(() => ({}));
      if (r.ok) d = body; else err = body.error || I18N[askLang].err;
    } catch (_) {
      err = I18N[askLang].net;
    } finally {
      clearTimeout(timer);
      busy = false; btn.disabled = false; btn.textContent = t("ask");
    }
    if (d) {
      const item = { q: question, lang: askLang, ts: Date.now(), d: keep(d) };
      fillCard(card, item);
      history.unshift(item); save();
      q.value = ""; updateCount();
    } else {
      // Hatalar saklanmaz; soru kutuda kalır, tekrar denenebilir.
      fillCard(card, { q: question, lang: askLang, d: { answer: err, answered: false } });
    }
  });
})();
