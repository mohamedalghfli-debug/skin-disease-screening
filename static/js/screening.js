"use strict";
/* Screening workspace: strategy choice, selection checks, animated preview and the live
   analysis overlay. The server re-validates everything; these checks only give faster
   feedback. Progress steps advance on real request events only (no timers, no delays). */
(function () {
  const form = document.getElementById("screening-form");
  if (!form) return;

  const $ = id => document.getElementById(id);
  const input = $("image-input");
  const dropzone = $("dropzone");
  const preview = $("preview");
  const submit = $("run-screening");
  const errorBox = $("upload-error");
  const errorText = $("upload-error-text");
  const emptyState = $("preview-empty");
  const filledState = $("preview-filled");
  const overlay = $("analysis");
  const overlayImage = $("analysis-image");
  const overlayTitle = $("analysis-title");
  const overlayStrategy = $("analysis-strategy");
  const stepList = $("analysis-steps");
  const stepTemplate = $("step-template");
  // Automatic AI image suitability check (only when the server has it configured).
  const aiCheck = form.dataset.aiCheck === "1";
  const suitability = $("suitability-feedback");
  const suitabilityConfirm = $("suitability-confirm");
  let localOverride = false; // set only by the explicit "Continue with local screening" action

  const maxBytes = Number(form.dataset.maxBytes);
  const extensions = form.dataset.extensions.split(",");
  const unavailable = submit.hasAttribute("data-unavailable");
  let selected = null;
  let previewUrl = null;
  let busy = false;
  let steps = [];

  const formatBytes = b => b >= 1048576 ? (b / 1048576).toFixed(2) + " MB" : (b / 1024).toFixed(1) + " KB";

  function selectedStrategy() {
    return form.querySelector("input[name=strategy]:checked");
  }

  function showError(message) {
    errorText.textContent = message;
    errorBox.hidden = false;
  }

  function clearSelection() {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    previewUrl = null;
    selected = null;
    input.value = "";
    preview.removeAttribute("src");
    filledState.hidden = true;
    filledState.classList.remove("is-entering");
    emptyState.hidden = false;
    submit.disabled = true;
    errorBox.hidden = true;
    hideSuitability();
  }

  /* ---------------------------------------------------------------- image suitability feedback */
  function hideSuitability() {
    if (!suitability) return;
    suitability.hidden = true;
    if (suitabilityConfirm) suitabilityConfirm.checked = false;
  }

  // kind: irrelevant | poor_quality | uncertain | no_clear_screening_target | unavailable
  function showSuitability(kind, title, message, detail) {
    if (!suitability) { showError(message); return; }
    const canContinueLocally = ["uncertain", "no_clear_screening_target", "unavailable"].includes(kind);
    $("suitability-title").textContent = title;
    $("suitability-message").textContent = message;
    const detailEl = $("suitability-detail");
    detailEl.textContent = detail ? "Image check note: " + detail : "";
    detailEl.hidden = !detail;
    $("suitability-confirm-row").hidden = !canContinueLocally;
    suitabilityConfirm.checked = false;
    suitability.querySelector("[data-suitability-action=retry]").hidden = kind !== "unavailable";
    const local = suitability.querySelector("[data-suitability-action=local]");
    local.hidden = !canContinueLocally;
    local.disabled = true;
    suitability.hidden = false;
    suitability.classList.remove("is-entering");
    void suitability.offsetWidth;
    suitability.classList.add("is-entering");
  }

  if (suitability) {
    suitabilityConfirm.addEventListener("change", () => {
      suitability.querySelector("[data-suitability-action=local]").disabled = !suitabilityConfirm.checked;
    });
    suitability.addEventListener("click", event => {
      const button = event.target.closest("[data-suitability-action]");
      if (!button || button.disabled || busy) return;
      const action = button.dataset.suitabilityAction;
      if (action === "replace") { input.click(); return; }
      if (!selected) return;
      if (action === "local") {
        if (!suitabilityConfirm.checked) return;
        localOverride = true;
      }
      hideSuitability();
      form.requestSubmit ? form.requestSubmit() : form.dispatchEvent(new Event("submit", { cancelable: true }));
    });
  }

  function choose(file) {
    if (busy || !file) return;
    clearSelection();
    const extension = (file.name.split(".").pop() || "").toLowerCase();
    if (!file.name.includes(".") || !extensions.includes(extension)) {
      showError("Unsupported file type. Please choose a " + extensions.map(e => e.toUpperCase()).join(", ") + " image.");
      return;
    }
    if (!file.size) { showError("This file is empty. Please choose another image."); return; }
    if (file.size >= maxBytes) {
      showError("This image is " + formatBytes(file.size) + ". Please choose an image smaller than " + formatBytes(maxBytes) + ".");
      return;
    }
    const url = URL.createObjectURL(file);
    previewUrl = url;
    preview.onload = function () {
      if (url !== previewUrl) return;
      selected = file;
      $("file-name").textContent = file.name;
      $("file-format").textContent = extension === "jpg" ? "JPEG" : extension.toUpperCase();
      $("file-dimensions").textContent = preview.naturalWidth + " × " + preview.naturalHeight + " px";
      $("file-size").textContent = formatBytes(file.size);
      emptyState.hidden = true;
      filledState.hidden = false;
      filledState.classList.remove("is-entering");
      void filledState.offsetWidth; // restart the entrance animation
      filledState.classList.add("is-entering");
      submit.disabled = unavailable || !selectedStrategy();
    };
    preview.onerror = function () {
      if (url !== previewUrl) return;
      clearSelection();
      showError("This image could not be read. It may be damaged or in an unsupported format.");
    };
    preview.src = url;
  }

  /* ---------------------------------------------------------------- analysis overlay */
  function buildSteps(strategyInput) {
    // Model steps describe exactly the models the chosen strategy runs on the server.
    const modelSteps = strategyInput ? JSON.parse(strategyInput.dataset.steps || "[]") : ["Running Model Analysis"];
    const checking = aiCheck && !localOverride ? ["Checking Image Suitability"] : [];
    const labels = ["Preparing Image", "Validating Input", ...checking, ...modelSteps, "Preparing Screening Report"];
    stepList.textContent = "";
    steps = labels.map(label => {
      const li = stepTemplate.content.firstElementChild.cloneNode(true);
      li.querySelector(".step-text").textContent = label;
      stepList.append(li);
      return li;
    });
    overlayStrategy.textContent = strategyInput
      ? strategyInput.dataset.label + " · " + strategyInput.dataset.arch : "";
  }

  // active: indexes running now; done: every step before `doneBefore` is complete.
  function setSteps(active, doneBefore) {
    steps.forEach((li, i) => {
      li.classList.toggle("is-done", i < doneBefore);
      li.classList.toggle("is-active", active.includes(i));
    });
    overlayTitle.textContent = active.length ? steps[active[0]].querySelector(".step-text").textContent.split(" · ")[0] : "";
  }

  function stopAnalysis() {
    busy = false;
    overlay.hidden = true;
    form.removeAttribute("aria-busy");
    submit.disabled = !selected || unavailable;
  }

  /* ---------------------------------------------------------------- events */
  input.addEventListener("change", () => choose(input.files[0]));
  $("replace-image").addEventListener("click", () => input.click());
  $("remove-image").addEventListener("click", clearSelection);
  ["dragenter", "dragover"].forEach(t => dropzone.addEventListener(t, e => { e.preventDefault(); dropzone.classList.add("is-dragover"); }));
  ["dragleave", "drop"].forEach(t => dropzone.addEventListener(t, e => { e.preventDefault(); dropzone.classList.remove("is-dragover"); }));
  dropzone.addEventListener("drop", e => choose(e.dataTransfer.files[0]));

  form.addEventListener("submit", event => {
    event.preventDefault();
    if (!selected || busy || submit.disabled) return;
    busy = true;
    submit.disabled = true;
    errorBox.hidden = true;
    hideSuitability();
    form.setAttribute("aria-busy", "true");

    const strategy = selectedStrategy();
    buildSteps(strategy);
    overlayImage.src = previewUrl;
    overlay.hidden = false;
    setSteps([0], 0);

    const data = new FormData();
    data.append("image", selected, selected.name);
    if (strategy) data.append("strategy", strategy.value);
    if (localOverride) data.append("ai_override", "1");
    localOverride = false; // the override applies to this one submission only
    const xhr = new XMLHttpRequest();
    xhr.open("POST", form.action);
    // Bytes sent: validation and all model steps now run inside the single server request.
    xhr.upload.addEventListener("load", () => {
      const serverSteps = steps.map((_, i) => i).slice(1, steps.length - 1);
      setSteps(serverSteps, 1);
    });
    xhr.addEventListener("load", () => {
      if (xhr.status >= 200 && xhr.status < 300 && xhr.responseURL.includes("/result/")) {
        setSteps([steps.length - 1], steps.length - 1);
        window.location.assign(xhr.responseURL);
        return;
      }
      const doc = new DOMParser().parseFromString(xhr.responseText || "", "text/html");
      const message = doc.querySelector("[data-error-message]");
      const outcome = doc.querySelector("[data-suitability]");
      stopAnalysis();
      if (outcome && message) {
        const detail = doc.querySelector("[data-error-detail]");
        showSuitability(outcome.dataset.suitability, outcome.dataset.errorHeading || "", message.textContent.trim(),
                        detail ? detail.textContent.trim() : "");
        return;
      }
      showError(message ? message.textContent.trim() : "The screening could not be completed. Please try again.");
    });
    xhr.addEventListener("error", () => {
      stopAnalysis();
      showError("The connection to the server failed. Check the History page before retrying, as the screening may have completed.");
    });
    xhr.send(data);
  });

  window.addEventListener("pageshow", e => { if (e.persisted) stopAnalysis(); });
})();
