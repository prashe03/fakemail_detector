const HISTORY_KEY = "mailshield_recent_checks_v1";
let currentMode = "paste";
let selectedFile = null;

const rawEmailEl = document.getElementById("raw-email");
const subjectEl = document.getElementById("subject");
const fromEl = document.getElementById("from-header");
const replyToEl = document.getElementById("reply-to-header");
const fileInput = document.getElementById("eml-file");
const dropZone = document.getElementById("drop-zone");
const fileNameLabel = document.getElementById("file-name-label");
const pastePane = document.getElementById("paste-pane");
const uploadPane = document.getElementById("upload-pane");
const errorBanner = document.getElementById("error-banner");
const submitBtn = document.getElementById("submit-btn");
const submitText = document.getElementById("submit-text");

function setMode(mode) {
  currentMode = mode;
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.mode === mode);
  });
  pastePane.classList.toggle("hidden", mode !== "paste");
  uploadPane.classList.toggle("hidden", mode !== "upload");
  hideError();
}

function showError(msg) {
  errorBanner.textContent = msg;
  errorBanner.classList.remove("hidden");
}

function hideError() {
  errorBanner.classList.add("hidden");
  errorBanner.textContent = "";
}

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => setMode(btn.dataset.mode));
});

document.getElementById("paste-clipboard-btn").addEventListener("click", async () => {
  hideError();
  try {
    if (!navigator.clipboard || !navigator.clipboard.readText) {
      showError("Clipboard paste isn't available here — just press Ctrl+V inside the text box.");
      rawEmailEl.focus();
      return;
    }
    const text = await navigator.clipboard.readText();
    if (!text.trim()) {
      showError("Your clipboard appears to be empty.");
      return;
    }
    rawEmailEl.value = text;
  } catch {
    showError("Browser blocked clipboard access — press Ctrl+V inside the text box instead.");
    rawEmailEl.focus();
  }
});

async function runUploadScan(file) {
  if (!file) return;
  selectedFile = file;
  fileNameLabel.textContent = `Selected: ${file.name} (${file.size.toLocaleString()} bytes)`;
  hideError();
  submitBtn.disabled = true;
  submitText.textContent = "Scanning file...";

  try {
    const formData = new FormData();
    formData.append("file", file);
    const response = await fetch("/api/analyze", { method: "POST", body: formData });
    const data = await response.json();
    if (!response.ok) {
      showError(data.error || "Could not scan this file.");
      return;
    }
    renderResult(data, file.name);
    saveToHistory(data, file.name, "");
  } catch {
    showError("Network error while scanning the file.");
  } finally {
    submitBtn.disabled = false;
    submitText.textContent = "Check If Real or Fake";
  }
}

fileInput.addEventListener("change", () => {
  const file = fileInput.files[0] || null;
  if (file) runUploadScan(file);
});

["dragenter", "dragover"].forEach((evt) => {
  dropZone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropZone.classList.add("dragover");
  });
});

["dragleave", "drop"].forEach((evt) => {
  dropZone.addEventListener(evt, (e) => {
    e.preventDefault();
    dropZone.classList.remove("dragover");
  });
});

dropZone.addEventListener("drop", (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (file) runUploadScan(file);
});

function renderResult(data, labelOverride = "") {
  document.getElementById("result-placeholder").classList.add("hidden");
  document.getElementById("result-content").classList.remove("hidden");

  const pct = Math.round((data.fake_probability || 0) * 1000) / 10;
  const risk = (data.risk_level || "Low").toLowerCase();

  const badge = document.getElementById("verdict-badge");
  badge.textContent = `${data.risk_level} Risk`;
  badge.className = `verdict-badge ${risk}`;

  const banner = document.getElementById("verdict-banner");
  banner.className = `verdict-banner ${risk}`;
  document.getElementById("verdict-title").textContent =
    data.verdict_title || (risk === "high" ? "Likely Fake / Scam" : "Likely Real (Safe)");
  document.getElementById("verdict-advice").textContent = data.recommended_action || "";

  const circumference = 314.16;
  const offset = circumference - circumference * Math.min(Math.max(data.fake_probability, 0), 1);
  const gaugeFill = document.getElementById("gauge-fill");
  gaugeFill.style.strokeDashoffset = String(offset);
  gaugeFill.style.stroke =
    risk === "high" ? "var(--danger)" : risk === "medium" ? "var(--warn)" : "var(--ok)";

  document.getElementById("prob-value").textContent = `${pct.toFixed(1)}%`;
  document.getElementById("pred-text").textContent = data.verdict_title || data.prediction;
  document.getElementById("risk-text").textContent = data.risk_level;
  document.getElementById("url-count-text").textContent = String(data.url_count ?? 0);

  const flagsList = document.getElementById("red-flags-list");
  flagsList.innerHTML = "";
  if (data.red_flags && data.red_flags.length > 0) {
    data.red_flags.forEach((flag) => {
      const li = document.createElement("li");
      li.textContent = flag;
      flagsList.appendChild(li);
    });
  } else {
    const li = document.createElement("li");
    li.textContent = "No suspicious links or sender-spoofing tricks found.";
    flagsList.appendChild(li);
  }

  const urlsBlock = document.getElementById("urls-block");
  const urlsList = document.getElementById("urls-list");
  urlsList.innerHTML = "";
  if (data.urls_found && data.urls_found.length > 0) {
    urlsBlock.classList.remove("hidden");
    data.urls_found.slice(0, 8).forEach((url) => {
      const span = document.createElement("span");
      span.className = "url-chip";
      span.textContent = url;
      urlsList.appendChild(span);
    });
  } else {
    urlsBlock.classList.add("hidden");
  }

  const spamList = document.getElementById("spam-terms-list");
  const hamList = document.getElementById("ham-terms-list");
  spamList.innerHTML = "";
  hamList.innerHTML = "";

  const fakeReasons = data.friendly_signals?.fake_reasons || [];
  const realReasons = data.friendly_signals?.real_reasons || [];

  (fakeReasons.length ? fakeReasons : ["No strong fake clues"]).forEach((text) => {
    const li = document.createElement("li");
    li.textContent = text;
    spamList.appendChild(li);
  });

  (realReasons.length ? realReasons : ["No strong real clues"]).forEach((text) => {
    const li = document.createElement("li");
    li.textContent = text;
    hamList.appendChild(li);
  });

  if (window.innerWidth <= 960) {
    document.getElementById("result-card").scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

function getHistory() {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY) || "[]");
  } catch {
    return [];
  }
}

function saveToHistory(data, titleText, rawInput) {
  try {
    const title =
      titleText ||
      data.subject ||
      (rawInput ? rawInput.split("\n")[0].slice(0, 50) : "Checked Email");
    const entry = {
      title: title || "Checked Email",
      raw_text: rawInput,
      result: data,
      ts: Date.now(),
    };
    const next = [entry, ...getHistory()].slice(0, 5);
    localStorage.setItem(HISTORY_KEY, JSON.stringify(next));
    renderHistory();
  } catch {
    // Ignore storage errors
  }
}

function renderHistory() {
  const section = document.getElementById("recent-section");
  const list = document.getElementById("recent-list");
  const items = getHistory();
  if (!items.length) {
    section.classList.add("hidden");
    return;
  }
  section.classList.remove("hidden");
  list.innerHTML = "";
  items.forEach((item) => {
    const risk = (item.result.risk_level || "Low").toLowerCase();
    const pct = Math.round((item.result.fake_probability || 0) * 100);
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "recent-item";
    btn.innerHTML = `
      <div class="recent-top">
        <span class="verdict-badge ${risk}">${item.result.risk_level} Risk</span>
        <span>${pct}% fake</span>
      </div>
      <div class="recent-title"></div>
    `;
    btn.querySelector(".recent-title").textContent = item.title;
    btn.addEventListener("click", () => {
      if (item.raw_text) {
        setMode("paste");
        rawEmailEl.value = item.raw_text;
      }
      renderResult(item.result, item.title);
    });
    list.appendChild(btn);
  });
}

document.getElementById("clear-history-btn").addEventListener("click", () => {
  localStorage.removeItem(HISTORY_KEY);
  renderHistory();
});

document.getElementById("analyze-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  hideError();

  if (currentMode === "upload") {
    if (!selectedFile) {
      showError("Please choose or drop an .eml file first.");
      return;
    }
    await runUploadScan(selectedFile);
    return;
  }

  const rawText = rawEmailEl.value;
  const payload = {
    raw_text: rawText,
    subject: subjectEl.value,
    from_header: fromEl.value,
    reply_to_header: replyToEl.value,
  };

  if (!rawText.trim() && !payload.subject.trim()) {
    showError("Please paste an email or upload an .eml file to check.");
    return;
  }

  submitBtn.disabled = true;
  submitText.textContent = "Checking...";

  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) {
      showError(data.error || "Analysis failed.");
      return;
    }
    renderResult(data);
    saveToHistory(data, payload.subject || data.subject, rawText);
  } catch {
    showError("Network error while contacting the detection server.");
  } finally {
    submitBtn.disabled = false;
    submitText.textContent = "Check If Real or Fake";
  }
});

renderHistory();
