"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const form = $("form"), q = $("q"), btn = $("btn"), count = $("count");
  const result = $("result"), answer = $("answer"), emergency = $("emergency");
  const sources = $("sources"), srclist = $("srclist"), disclaimer = $("disclaimer");
  const figs = $("figs");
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
    if (!busy) result.hidden = true; // önceki cevap diğer dilde kalmasın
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

  // Cevabı güvenli biçimde (textContent ile) paragraf ve madde olarak çiz.
  function renderAnswer(text) {
    answer.replaceChildren();
    let list = null;
    for (const raw of text.split("\n")) {
      const line = raw.trim();
      if (!line) { list = null; continue; }
      const m = line.match(/^[-*•]\s+(.*)$/);
      if (m) {
        if (!list) { list = document.createElement("ul"); answer.appendChild(list); }
        const li = document.createElement("li");
        li.textContent = m[1].replace(/\*\*/g, "");
        list.appendChild(li);
      } else {
        list = null;
        const p = document.createElement("p");
        p.textContent = line.replace(/\*\*/g, "");
        answer.appendChild(p);
      }
    }
  }

  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text) e.textContent = text;
    return e;
  };

  // Kaynak bölümdeki fotoğraflar (MSD adresinden, emeği geçenle). Hassas olanlar bulanık gelir.
  function renderFigs(list) {
    figs.replaceChildren();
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
        const b = el("button", "reveal", t("reveal"));
        b.type = "button";
        b.addEventListener("click", () => fig.classList.remove("blur"));
        ph.appendChild(b);
      }
      const cap = el("figcaption");
      cap.append(el("b", "", `${im.title} [${im.ref}]`));
      if (im.caption) cap.append(im.caption);
      const small = el("small", "", t("photo") + (im.credit ? im.credit + " · " : ""));
      const a = el("a", "", "MSD Veterinary Manual");
      a.href = im.page; a.target = "_blank"; a.rel = "noopener";
      small.append(a);
      cap.append(small);
      fig.append(ph, cap);
      figs.appendChild(fig);
    }
    figs.hidden = !figs.childElementCount;
  }

  function show(d) {
    result.hidden = false;
    emergency.hidden = !d.emergency_message;
    emergency.textContent = d.emergency_message || "";
    renderAnswer(d.answer || "");
    answer.classList.toggle("none", !d.answered);
    renderFigs(d.images || []);
    srclist.replaceChildren();
    (d.sources || []).forEach((s) => {
      const li = document.createElement("li");
      const ref = document.createElement("span");
      ref.className = "ref";
      ref.textContent = s.refs.map((n) => `[${n}]`).join("");
      const a = document.createElement("a");
      a.href = s.url; a.target = "_blank"; a.rel = "noopener"; a.textContent = s.label;
      li.append(ref, " ", a);
      srclist.appendChild(li);
    });
    sources.hidden = !(d.sources && d.sources.length);
    disclaimer.textContent = d.disclaimer || "";
  }

  function fail(msg) {
    result.hidden = false;
    emergency.hidden = true;
    sources.hidden = true; figs.hidden = true;
    disclaimer.textContent = "";
    answer.className = "answer none";
    answer.textContent = msg;
  }

  form.addEventListener("submit", async (e) => {
    e.preventDefault();
    const question = q.value.trim();
    if (busy || question.length < 3) { q.focus(); return; }
    busy = true; btn.disabled = true; btn.textContent = t("asking");
    result.hidden = false; result.classList.add("loading");
    answer.className = "answer"; answer.textContent = t("searching");
    emergency.hidden = true; sources.hidden = true; figs.hidden = true; disclaimer.textContent = "";
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 90000);
    try {
      const r = await fetch("/api/ask", {
        method: "POST", headers: { "Content-Type": "application/json", "X-Lang": lang },
        body: JSON.stringify({ question, lang }), signal: ctl.signal,
      });
      const d = await r.json().catch(() => ({}));
      if (!r.ok) fail(d.error || t("err"));
      else show(d);
    } catch (_) {
      fail(t("net"));
    } finally {
      clearTimeout(timer);
      busy = false; btn.disabled = false; btn.textContent = t("ask");
      result.classList.remove("loading");
    }
  });
})();
