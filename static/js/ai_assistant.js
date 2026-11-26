"use strict";
/* Optional AI features: result explanation card and the floating educational assistant.
   All AI text is inserted with textContent (never innerHTML). Every request carries the
   per-session CSRF token; the server reads results from its own database, so nothing here
   can change a stored prediction. */
(function () {
  const tokenMeta = document.querySelector('meta[name="csrf-token"]');
  const csrf = tokenMeta ? tokenMeta.content : "";

  async function postJSON(url, body) {
    let response;
    try {
      response = await fetch(url, {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-CSRF-Token": csrf },
        body: JSON.stringify(body),
        credentials: "same-origin"
      });
    } catch (error) {
      throw new Error("The connection to the server failed. Please try again.");
    }
    let data = null;
    try { data = await response.json(); } catch (error) { data = null; }
    if (!response.ok || !data || !data.ok) {
      throw new Error((data && data.message) || "The request could not be completed. Please try again.");
    }
    return data;
  }

  /* ================================================================ result explanation */
  const card = document.getElementById("ai-explain");
  if (card) {
    const controls = card.querySelector("[data-explain-controls]");
    const button = card.querySelector("[data-explain]");
    const label = button.querySelector("[data-label]");
    const status = card.querySelector(".ai-explain-status");
    const errorBox = card.querySelector(".ai-explain-error");
    const body = card.querySelector(".ai-explain-body");
    const list = card.querySelector(".ai-explain-list");
    const fields = JSON.parse(card.dataset.fields || "[]");
    let loading = false;

    function setOpen(open) {
      body.hidden = !open;
      button.setAttribute("aria-expanded", String(open));
      label.textContent = open ? "Hide Explanation" : "Show Explanation";
      if (open) {
        body.classList.remove("is-entering");
        void body.offsetWidth;
        body.classList.add("is-entering");
      }
    }

    function render(explanation) {
      list.textContent = "";
      fields.forEach(([key, title]) => {
        if (!explanation[key]) return;
        const row = document.createElement("div");
        const dt = document.createElement("dt");
        const dd = document.createElement("dd");
        dt.textContent = title;
        dd.textContent = explanation[key];
        row.append(dt, dd);
        list.append(row);
      });
      card.setAttribute("data-loaded", "");
    }

    async function load() {
      if (loading) return;
      loading = true;
      button.disabled = true;
      errorBox.hidden = true;
      status.hidden = false;
      try {
        const data = await postJSON(card.dataset.endpoint, { request_id: card.dataset.requestId });
        render(data.explanation);
        controls.hidden = false;
        setOpen(true);
      } catch (error) {
        errorBox.querySelector("[data-error-text]").textContent = error.message;
        errorBox.hidden = false;
      } finally {
        status.hidden = true;
        button.disabled = false;
        loading = false;
      }
    }

    button.addEventListener("click", () => {
      if (card.hasAttribute("data-loaded")) setOpen(body.hidden);
      else load();
    });
    errorBox.querySelector("[data-explain-retry]").addEventListener("click", load);
    // Generated automatically when the result opens (once; later visits show the saved text).
    if (!card.hasAttribute("data-loaded")) load();
  }

  /* ================================================================ educational assistant */
  const chat = document.getElementById("ai-chat");
  if (!chat) return;

  const launcher = chat.querySelector("[data-chat-open]");
  const panel = chat.querySelector(".ai-chat-panel");
  const log = chat.querySelector(".ai-chat-log");
  const form = chat.querySelector(".ai-chat-form");
  const field = chat.querySelector("textarea");
  const send = chat.querySelector(".ai-chat-send");
  const suggestions = chat.querySelector(".ai-chat-suggestions");
  const requestId = chat.dataset.requestId || null;
  const maxChars = Number(chat.dataset.maxChars) || 800;
  let pending = false;
  let restored = false;

  // Plain-text rendering: paragraphs and "- " bullet lines, built as DOM nodes.
  function addMessage(role, text, extraClass) {
    const bubble = document.createElement("div");
    bubble.className = "ai-msg ai-msg-" + role + (extraClass ? " " + extraClass : "");
    let listEl = null;
    String(text).split(/\n+/).forEach(line => {
      const trimmed = line.trim();
      if (!trimmed) return;
      const bullet = /^[-*•]\s+/.test(trimmed);
      if (bullet) {
        if (!listEl) { listEl = document.createElement("ul"); bubble.append(listEl); }
        const li = document.createElement("li");
        li.textContent = trimmed.replace(/^[-*•]\s+/, "").replace(/\*\*/g, "");
        listEl.append(li);
      } else {
        listEl = null;
        const p = document.createElement("p");
        p.textContent = trimmed.replace(/\*\*/g, "");
        bubble.append(p);
      }
    });
    log.append(bubble);
    log.scrollTop = log.scrollHeight;
    return bubble;
  }

  function typing() {
    const bubble = document.createElement("div");
    bubble.className = "ai-msg ai-msg-assistant ai-msg-typing";
    bubble.setAttribute("aria-label", "The assistant is typing");
    bubble.innerHTML = '<span class="ai-dots" aria-hidden="true"><i></i><i></i><i></i></span>';
    log.append(bubble);
    log.scrollTop = log.scrollHeight;
    return bubble;
  }

  function clearLog() {
    log.querySelectorAll(".ai-msg:not(.ai-msg-intro)").forEach(el => el.remove());
    suggestions.hidden = false;
  }

  async function restore() {
    if (restored) return;
    restored = true;
    try {
      const url = chat.dataset.history + (requestId ? "?request_id=" + encodeURIComponent(requestId) : "");
      const response = await fetch(url, { credentials: "same-origin" });
      const data = await response.json();
      if (data.ok && data.messages.length) {
        data.messages.forEach(m => addMessage(m.role === "user" ? "user" : "assistant", m.text));
        suggestions.hidden = true;
      }
    } catch (error) { /* history is a convenience only */ }
  }

  function setOpen(open) {
    panel.hidden = !open;
    launcher.setAttribute("aria-expanded", String(open));
    chat.classList.toggle("is-open", open);
    if (open) {
      restore();
      setTimeout(() => field.focus({ preventScroll: true }), 60);
    } else {
      launcher.focus({ preventScroll: true });
    }
  }

  function autosize() {
    field.style.height = "auto";
    field.style.height = Math.min(field.scrollHeight, 120) + "px";
  }

  async function ask(text) {
    const message = text.trim();
    if (pending) return;
    if (!message) { field.focus(); return; }
    if (message.length > maxChars) {
      addMessage("assistant", "Please shorten your question to " + maxChars + " characters or fewer.", "ai-msg-error");
      return;
    }
    pending = true;
    send.disabled = true;
    suggestions.hidden = true;
    addMessage("user", message);
    field.value = "";
    autosize();
    const indicator = typing();
    try {
      const data = await postJSON(chat.dataset.endpoint, { message: message, request_id: requestId });
      indicator.remove();
      addMessage("assistant", data.reply);
    } catch (error) {
      indicator.remove();
      addMessage("assistant", error.message, "ai-msg-error");
    } finally {
      pending = false;
      send.disabled = false;
    }
  }

  launcher.addEventListener("click", () => setOpen(panel.hidden));
  chat.querySelector("[data-chat-close]").addEventListener("click", () => setOpen(false));
  chat.querySelector("[data-chat-clear]").addEventListener("click", async () => {
    if (pending) return;
    try {
      await postJSON(chat.dataset.clear, { request_id: requestId });
      clearLog();
    } catch (error) {
      addMessage("assistant", error.message, "ai-msg-error");
    }
  });
  suggestions.addEventListener("click", event => {
    const chip = event.target.closest("[data-chat-suggest]");
    if (chip) ask(chip.textContent);
  });
  form.addEventListener("submit", event => { event.preventDefault(); ask(field.value); });
  field.addEventListener("input", autosize);
  field.addEventListener("keydown", event => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); ask(field.value); }
  });
  document.addEventListener("keydown", event => { if (event.key === "Escape" && !panel.hidden) setOpen(false); });
  // Mobile keyboards resize the visual viewport: keep the latest message in view.
  if (window.visualViewport) {
    window.visualViewport.addEventListener("resize", () => { if (!panel.hidden) log.scrollTop = log.scrollHeight; });
  }
})();
