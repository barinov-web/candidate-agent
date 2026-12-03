(function () {
  "use strict";
  var KEY = "ra_code";
  var $ = function (id) { return document.getElementById(id); };
  var gate = $("gate"), chat = $("chat"), log = $("log"), chips = $("chips");
  var form = $("ask-form"), question = $("question"), send = $("send");
  var busy = false;

  var LANG_KEY = "ra_lang";
  var EXAMPLES = {
    auto: [
      "Czym zajmuje się Dmytro i jakiej roli szuka?",
      "What AI projects has Dmytro built?",
      "Jakie technologie zna najlepiej?",
      "What are his limitations?",
      "Does Dmytro know about prompt injection?",
      "Czy może pracować w Polsce na B2B?"
    ],
    en: [
      "What role is Dmytro looking for?",
      "What AI projects has Dmytro built?",
      "Which technologies does he know best?",
      "What are his limitations?",
      "Does Dmytro know about prompt injection?",
      "Can he work in Poland on B2B?"
    ],
    pl: [
      "Czym zajmuje się Dmytro i jakiej roli szuka?",
      "Jakie projekty AI zbudował Dmytro?",
      "Jakie technologie zna najlepiej?",
      "Jakie ma ograniczenia?",
      "Czy Dmytro zna temat prompt injection?",
      "Czy może pracować w Polsce na B2B?"
    ],
    uk: [
      "Яку роль шукає Dmytro?",
      "Які AI-проєкти зробив Dmytro?",
      "Які технології він знає найкраще?",
      "Які в нього обмеження?",
      "Чи знає Dmytro про prompt injection?",
      "Чи може він працювати в Польщі на B2B?"
    ]
  };
  var PLACEHOLDER = {
    auto: "Ask about experience, projects, skills...",
    en: "Ask about experience, projects, skills...",
    pl: "Zapytaj o doświadczenie, projekty, umiejętności...",
    uk: "Запитайте про досвід, проєкти, навички..."
  };
  var QUOTA = {
    en: function (q) { return "Free demo plan: " + q.remaining_today + " of " + q.per_day + " questions left today for your code, up to " + q.per_minute + " per minute. Limits reset at 00:00 UTC."; },
    pl: function (q) { return "Darmowy plan demo: zostało " + q.remaining_today + " z " + q.per_day + " pytań na dziś dla Twojego kodu, do " + q.per_minute + " na minutę. Limity odnawiają się o 00:00 UTC."; },
    uk: function (q) { return "Безкоштовний демо-план: сьогодні для вашого коду лишилося " + q.remaining_today + " з " + q.per_day + " питань, до " + q.per_minute + " на хвилину. Ліміти оновлюються о 00:00 UTC."; }
  };
  var lastQuota = null;
  function renderQuota() {
    var el = $("quota");
    if (!lastQuota) { el.hidden = true; return; }
    el.textContent = (QUOTA[getLang()] || QUOTA.en)(lastQuota);
    el.hidden = false;
  }
  async function refreshQuota() {
    var code = getCode();
    if (!code) return;
    try {
      var r = await fetch("/v1/limits", { headers: { "Authorization": "Bearer " + code, "X-Channel": "web" } });
      if (r.ok) { lastQuota = await r.json(); renderQuota(); }
    } catch (e) {}
  }

  function getLang() { try { return sessionStorage.getItem(LANG_KEY) || "auto"; } catch (e) { return "auto"; } }
  function setLang(v) { try { sessionStorage.setItem(LANG_KEY, v); } catch (e) {} }

  function getCode() { try { return sessionStorage.getItem(KEY) || ""; } catch (e) { return ""; } }
  function setCode(v) { try { v ? sessionStorage.setItem(KEY, v) : sessionStorage.removeItem(KEY); } catch (e) {} }

  function show() {
    var has = !!getCode();
    gate.hidden = has;
    chat.hidden = !has;
    if (has) question.focus(); else $("code").focus();
  }

  function addMsg(kind, text) {
    var el = document.createElement("div");
    el.className = "msg " + kind;
    el.textContent = text;   // textContent only: model output is untrusted
    log.appendChild(el);
    log.scrollTop = log.scrollHeight;
    return el;
  }

  function setBusy(v) { busy = v; send.disabled = v; }

  function authFailed(msg) {
    setCode("");
    show();
    var e = $("gate-error");
    e.textContent = msg || "Invalid or expired access code.";
    e.hidden = false;
  }

  async function ask(text) {
    if (busy || !text.trim()) return;
    setBusy(true);
    addMsg("user", text);
    var bot = addMsg("bot", "…");
    var got = false;
    try {
      var resp = await fetch("/v1/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json", "Authorization": "Bearer " + getCode(), "X-Channel": "web" },
        body: JSON.stringify({ question: text, stream: true, lang: getLang() })
      });
      if (!resp.ok) {
        var info = {};
        try { info = await resp.json(); } catch (e) {}
        bot.remove();
        if (resp.status === 401) { authFailed(info.message); return; }
        addMsg("err", info.message || ("Error " + resp.status));
        return;
      }
      var reader = resp.body.getReader();
      var dec = new TextDecoder();
      var buf = "";
      for (;;) {
        var r = await reader.read();
        if (r.done) break;
        buf += dec.decode(r.value, { stream: true });
        var parts = buf.split("\n\n");
        buf = parts.pop();
        for (var i = 0; i < parts.length; i++) {
          var ev = parseEvent(parts[i]);
          if (!ev) continue;
          if (ev.name === "delta") {
            if (!got) { bot.textContent = ""; got = true; }
            bot.textContent += ev.data.text || "";
            log.scrollTop = log.scrollHeight;
          } else if (ev.name === "error") {
            bot.className = "msg err";
            bot.textContent = ev.data.message || "Error";
            got = true;
          }
        }
      }
      if (!got) { bot.className = "msg err"; bot.textContent = "No answer received. Please try again."; }
    } catch (e) {
      bot.className = "msg err";
      bot.textContent = "Connection problem. Please try again.";
    } finally {
      setBusy(false);
      question.focus();
      refreshQuota();
    }
  }

  function parseEvent(block) {
    var name = "message", data = "";
    block.split("\n").forEach(function (line) {
      if (line.indexOf("event:") === 0) name = line.slice(6).trim();
      else if (line.indexOf("data:") === 0) data += line.slice(5).trim();
    });
    if (!data) return null;
    try { return { name: name, data: JSON.parse(data) }; } catch (e) { return null; }
  }

  function renderLang() {
    var lang = getLang();
    var opts = document.querySelectorAll("#lang [data-lang]");
    for (var i = 0; i < opts.length; i++) {
      opts[i].setAttribute("aria-checked", opts[i].getAttribute("data-lang") === lang ? "true" : "false");
    }
    question.placeholder = PLACEHOLDER[lang] || PLACEHOLDER.auto;
    renderQuota();
    chips.textContent = "";
    (EXAMPLES[lang] || EXAMPLES.auto).forEach(function (t) {
      var b = document.createElement("button");
      b.type = "button";
      b.className = "chip";
      b.textContent = t;
      b.addEventListener("click", function () { ask(t); });
      chips.appendChild(b);
    });
  }

  $("lang").addEventListener("click", function (e) {
    var b = e.target.closest("[data-lang]");
    if (!b) return;
    setLang(b.getAttribute("data-lang"));
    renderLang();
    question.focus();
  });
  renderLang();

  // Check the code with the server before opening the chat (no model call, no question spent).
  $("gate-form").addEventListener("submit", async function (e) {
    e.preventDefault();
    var v = $("code").value.trim();
    var err = $("gate-error"), btn = $("gate-form").querySelector("button");
    if (!v) return;
    err.hidden = true;
    btn.disabled = true;
    try {
      var resp = await fetch("/v1/profile", { headers: { "Authorization": "Bearer " + v, "X-Channel": "web" } });
      if (resp.ok) {
        setCode(v);
        $("code").value = "";
        show();
        refreshQuota();
        return;
      }
      var info = {};
      try { info = await resp.json(); } catch (x) {}
      err.textContent = resp.status === 401
        ? "This access code is not valid or has expired. / Ten kod dostępu jest nieprawidłowy lub wygasł."
        : (info.message || ("Error " + resp.status));
      err.hidden = false;
    } catch (x) {
      err.textContent = "Connection problem. Please try again.";
      err.hidden = false;
    } finally {
      btn.disabled = false;
    }
  });

  form.addEventListener("submit", function (e) {
    e.preventDefault();
    if (busy) return;   // an answer is still streaming: keep the typed question in the box
    var t = question.value;
    question.value = "";
    ask(t);
  });

  question.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); form.requestSubmit(); }
  });

  $("forget").addEventListener("click", function () { setCode(""); show(); });

  show();
  refreshQuota();
})();
