const urlInput = document.getElementById("urlInput");
const scanForm = document.getElementById("scanForm");
const scanBtn = document.getElementById("scanBtn");
const resetBtn = document.getElementById("resetBtn");
const clearHistoryBtn = document.getElementById("clearHistoryBtn");
const validationMessage = document.getElementById("validationMessage");
const loadingSection = document.getElementById("loadingSection");
const loadingMessage = document.getElementById("loadingMessage");
const resultSection = document.getElementById("resultSection");
const resultText = document.getElementById("resultText");
const scoreValue = document.getElementById("scoreValue");
const historyList = document.getElementById("historyList");

const STORAGE_KEY = "phishing_scan_history";
const backendUrl = "http://127.0.0.1:5000/predict";

function normalizeInputUrl(url) {
  const value = url.trim();
  if (!value) return "";
  if (/^https?:\/\//i.test(value)) {
    return value;
  }
  return `https://${value}`;
}

function isValidUrl(url) {
  try {
    const parsed = new URL(normalizeInputUrl(url));
    return Boolean(parsed.hostname);
  } catch {
    return false;
  }
}

function getStoredHistory() {
  return JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
}

function saveHistoryItem(entry) {
  const history = getStoredHistory();
  history.unshift(entry);
  localStorage.setItem(STORAGE_KEY, JSON.stringify(history.slice(0, 5)));
  renderHistory();
}

function renderHistory() {
  const history = getStoredHistory();
  historyList.innerHTML = "";

  if (!history.length) {
    const emptyItem = document.createElement("li");
    emptyItem.className = "history-item";
    emptyItem.textContent = "No scans yet.";
    historyList.appendChild(emptyItem);
    return;
  }

  history.forEach((item) => {
    const li = document.createElement("li");
    li.className = "history-item";
    li.textContent = `${item.result} • ${item.url}`;
    historyList.appendChild(li);
  });
}

async function getPredictionFromBackend(url) {
  const response = await fetch(backendUrl, {
    method: "POST",
    headers: {
      "Content-Type": "application/json"
    },
    body: JSON.stringify({ url })
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(errorText || "Backend request failed");
  }

  const data = await response.json();
  const isPhishing = data.prediction === "Phishing Website";
  const scoreNumber = Number(data.score);
  const score = Number.isFinite(scoreNumber) ? scoreNumber : (isPhishing ? 90 : 15);

  return {
    isPhishing,
    score,
    result: data.prediction || (isPhishing ? "Phishing Website" : "Safe Website")
  };
}

function showResult(prediction, url) {
  resultSection.classList.remove("hidden");
  resultText.textContent = prediction.result;
  resultText.className = `result-text ${prediction.isPhishing ? "phishing" : "safe"}`;
  scoreValue.textContent = `${prediction.score}%`;

  saveHistoryItem({
    url,
    result: prediction.result,
  });
}

function resetScan() {
  urlInput.value = "";
  validationMessage.textContent = "";
  loadingSection.classList.add("hidden");
  resultSection.classList.add("hidden");
  scanBtn.disabled = false;
  scanBtn.textContent = "Scan URL";
}

scanForm.addEventListener("submit", (event) => {
  event.preventDefault();

  const url = urlInput.value.trim();
  const normalized = normalizeInputUrl(url);
  validationMessage.textContent = "";

  if (!url) {
    validationMessage.textContent = "Please enter a website URL.";
    return;
  }

  if (!isValidUrl(url)) {
    validationMessage.textContent = "Please enter a valid website link (example: google.com or https://google.com).";
    return;
  }

  resultSection.classList.add("hidden");
  loadingSection.classList.remove("hidden");
  loadingMessage.textContent = "Scanning URL...";
  scanBtn.disabled = true;
  scanBtn.textContent = "Scanning...";
  getPredictionFromBackend(normalized)
    .then((prediction) => {
      loadingSection.classList.add("hidden");
      scanBtn.disabled = false;
      scanBtn.textContent = "Scan URL";
      showResult(prediction, normalized);
    })
    .catch(() => {
      loadingSection.classList.add("hidden");
      scanBtn.disabled = false;
      scanBtn.textContent = "Scan URL";
      validationMessage.textContent = "Backend is not running. Start model_training.py first, then open http://127.0.0.1:5000.";
    });
});

resetBtn.addEventListener("click", resetScan);

clearHistoryBtn.addEventListener("click", () => {
  localStorage.removeItem(STORAGE_KEY);
  renderHistory();
});

window.addEventListener("load", () => {
  renderHistory();
});
