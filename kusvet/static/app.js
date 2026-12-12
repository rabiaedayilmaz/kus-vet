"use strict";
(() => {
  const $ = (id) => document.getElementById(id);
  const form = $("form"), q = $("q"), btn = $("btn"), count = $("count");
  const result = $("result"), answer = $("answer"), emergency = $("emergency");
  const sources = $("sources"), srclist = $("srclist"), disclaimer = $("disclaimer");
  const figs = $("figs");
  let busy = false;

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
        const b = el("button", "reveal", "Hassas görüntü · Göster");
        b.type = "button";
        b.addEventListener("click", () => fig.classList.remove("blur"));
        ph.appendChild(b);
      }
      const cap = el("figcaption");
      cap.append(el("b", "", `${im.title} [${im.ref}]`));
      if (im.caption) cap.append(im.caption);
      const small = el("small", "", "Fotoğraf: " + (im.credit ? im.credit + " · " : ""));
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
    busy = true; btn.disabled = true; btn.textContent = "Aranıyor…";
    result.hidden = false; result.classList.add("loading");
    answer.className = "answer"; answer.textContent = "Kaynaklarda aranıyor…";
    emergency.hidden = true; sources.hidden = true; figs.hidden = true; disclaimer.textContent = "";
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 90000);
    try {
      const r = await fetch("/api/ask", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question }), signal: ctl.signal,
      });
      const d = await r.json().catch(() => ({}));
      if (!r.ok) fail(d.error || "Bir hata oluştu, lütfen tekrar deneyin.");
      else show(d);
    } catch (_) {
      fail("Bağlantı hatası veya zaman aşımı. Lütfen tekrar deneyin.");
    } finally {
      clearTimeout(timer);
      busy = false; btn.disabled = false; btn.textContent = "Sor";
      result.classList.remove("loading");
    }
  });
})();
