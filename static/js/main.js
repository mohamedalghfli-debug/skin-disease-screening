"use strict";
/* Site-wide behaviour. Every animated number or bar starts from the real value already
   rendered by the server, so the page is complete without JavaScript or with reduced motion. */
(function () {
  const root = document.documentElement;
  const motion = root.classList.contains("js-motion");

  /* ---------------------------------------------------------------- navigation */
  const header = document.querySelector(".site-header");
  const toggle = document.querySelector(".nav-toggle");
  const nav = document.getElementById("site-nav");

  function setNav(open) {
    if (!toggle || !nav) return;
    toggle.setAttribute("aria-expanded", String(open));
    toggle.setAttribute("aria-label", open ? "Close navigation" : "Open navigation");
    nav.classList.toggle("is-open", open);
  }
  if (toggle && nav) {
    toggle.addEventListener("click", () => setNav(toggle.getAttribute("aria-expanded") !== "true"));
    document.addEventListener("keydown", e => { if (e.key === "Escape") setNav(false); });
    document.addEventListener("click", e => {
      if (nav.classList.contains("is-open") && !nav.contains(e.target) && !toggle.contains(e.target)) setNav(false);
    });
    window.matchMedia("(min-width: 1181px)").addEventListener("change", e => { if (e.matches) setNav(false); });
  }
  if (header) {
    let ticking = false;
    const onScroll = () => {
      if (ticking) return;
      ticking = true;
      requestAnimationFrame(() => { header.classList.toggle("is-scrolled", window.scrollY > 8); ticking = false; });
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  /* ---------------------------------------------------------------- counters, bars, ring */
  function countUp(el) {
    const target = parseFloat(el.dataset.count);
    if (!isFinite(target) || !motion) return;
    const decimals = parseInt(el.dataset.decimals || "2", 10);
    const suffix = el.dataset.suffix || "";
    const finalText = el.textContent;
    const duration = 1100;
    const start = performance.now();
    function frame(now) {
      const t = Math.min(1, (now - start) / duration);
      const eased = 1 - Math.pow(1 - t, 3);
      el.textContent = (target * eased).toFixed(decimals) + suffix;
      if (t < 1) requestAnimationFrame(frame);
      else el.textContent = finalText; // always end on the server-rendered value
    }
    requestAnimationFrame(frame);
  }

  // Each animated element is observed on its own and animates once, when it scrolls into view.
  function activate(el) {
    if (el.dataset.activated) return;
    el.dataset.activated = "1";
    if (el.matches("[data-reveal]")) el.classList.add("is-visible");
    if (el.matches(".bar[data-animate], .confidence-ring")) el.classList.add("is-filled");
    if (el.matches("[data-count]")) countUp(el);
  }

  const targets = document.querySelectorAll("[data-reveal], .bar[data-animate], .confidence-ring, [data-count]");
  if (!motion || !("IntersectionObserver" in window)) {
    targets.forEach(activate);
  } else {
    const observer = new IntersectionObserver(entries => {
      entries.forEach(entry => {
        if (entry.isIntersecting) { activate(entry.target); observer.unobserve(entry.target); }
      });
    }, { threshold: 0.12, rootMargin: "0px 0px -40px 0px" });
    targets.forEach(t => observer.observe(t));
  }

  /* ---------------------------------------------------------------- hero scanner status (visual only) */
  const scanner = document.querySelector("[data-scanner-demo]");
  if (scanner) {
    const value = scanner.querySelector(".scan-status .value");
    const steps = Array.from(scanner.querySelectorAll(".scan-steps i"));
    const labels = JSON.parse(scanner.dataset.states || "[]");
    let index = 0;
    const show = i => {
      steps.forEach((s, n) => s.classList.toggle("on", n <= i));
      if (value) value.textContent = labels[i] || "";
    };
    show(0);
    if (motion && labels.length) {
      setInterval(() => {
        index = (index + 1) % labels.length;
        value.classList.add("is-swapping");
        setTimeout(() => { show(index); value.classList.remove("is-swapping"); }, 280);
      }, 2200);
    } else {
      show(labels.length - 1);
    }
  }

  /* ---------------------------------------------------------------- tabs (How It Works) */
  document.querySelectorAll("[data-tabs]").forEach(group => {
    const buttons = Array.from(group.querySelectorAll("[role=tab]"));
    buttons.forEach(button => button.addEventListener("click", () => {
      buttons.forEach(b => {
        const selected = b === button;
        b.setAttribute("aria-selected", String(selected));
        b.tabIndex = selected ? 0 : -1;
        document.getElementById(b.getAttribute("aria-controls")).hidden = !selected;
      });
    }));
    group.addEventListener("keydown", e => {
      const i = buttons.indexOf(document.activeElement);
      if (i < 0 || !["ArrowLeft", "ArrowRight"].includes(e.key)) return;
      const next = buttons[(i + (e.key === "ArrowRight" ? 1 : buttons.length - 1)) % buttons.length];
      next.focus();
      next.click();
    });
  });

  /* ---------------------------------------------------------------- history loading skeleton */
  const results = document.querySelector(".history-results");
  if (results) {
    const busy = () => results.classList.add("is-loading");
    document.querySelectorAll("[data-history-nav]").forEach(el =>
      el.addEventListener(el.tagName === "FORM" ? "submit" : "click", busy));
    window.addEventListener("pageshow", e => { if (e.persisted) results.classList.remove("is-loading"); });
  }

  /* ---------------------------------------------------------------- PDF download buttons */
  document.querySelectorAll("[data-pdf]").forEach(link => {
    link.addEventListener("click", async event => {
      event.preventDefault();
      if (link.hasAttribute("data-busy")) return;
      const label = link.querySelector("[data-label]");
      const original = label ? label.textContent : "";
      const status = document.getElementById(link.dataset.status || "download-status");
      link.setAttribute("data-busy", "");
      link.setAttribute("aria-busy", "true");
      if (label) label.textContent = "Preparing PDF…";
      if (status) status.textContent = "";
      try {
        const response = await fetch(link.href);
        const type = response.headers.get("Content-Type") || "";
        if (!response.ok || !type.includes("application/pdf")) throw new Error("The PDF report could not be generated. Please try again.");
        const url = URL.createObjectURL(await response.blob());
        const anchor = document.createElement("a");
        anchor.href = url;
        anchor.download = link.dataset.filename || "screening_report.pdf";
        document.body.append(anchor);
        anchor.click();
        anchor.remove();
        setTimeout(() => URL.revokeObjectURL(url), 2000);
      } catch (error) {
        if (status) status.textContent = error.message || "The PDF report could not be generated.";
      } finally {
        link.removeAttribute("data-busy");
        link.removeAttribute("aria-busy");
        if (label) label.textContent = original;
      }
    });
  });
})();
