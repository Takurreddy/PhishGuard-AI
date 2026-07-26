/**
 * PhishGuard AI — Popup Script
 * Handles URL scanning and result display.
 */

const API_BASE = "http://localhost:8000/api/v1";

// Load current tab URL on popup open
document.addEventListener("DOMContentLoaded", async () => {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const url = tab?.url || "";
  document.getElementById("currentUrl").textContent = url || "No URL detected";

  // Check if we have a cached result for this URL
  const cached = await getCachedResult(url);
  if (cached) {
    displayResult(cached);
  }
});

async function scanCurrentUrl() {
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  const url = tab?.url;

  if (!url || url.startsWith("chrome://") || url.startsWith("chrome-extension://")) {
    showError("Cannot scan browser internal pages.");
    return;
  }

  showLoading();

  try {
    const response = await fetch(`${API_BASE}/url/scan`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });

    if (!response.ok) {
      throw new Error(`Server error: ${response.status}`);
    }

    const data = await response.json();
    await cacheResult(url, data);
    displayResult(data);

    // Update extension icon based on result
    updateIcon(data.prediction);
  } catch (err) {
    showError(`Scan failed: ${err.message}. Is the PhishGuard backend running?`);
  }
}

function displayResult(data) {
  hideAll();
  document.getElementById("resultState").style.display = "block";

  const badge = document.getElementById("riskBadge");
  badge.className = `risk-badge ${data.prediction}`;

  const icons = { safe: "✅", suspicious: "⚠️", phishing: "🚨" };
  document.getElementById("predictionLabel").textContent =
    `${icons[data.prediction] || "❓"} ${capitalize(data.prediction)}`;
  document.getElementById("riskScore").textContent = `${data.risk_score}`;
  document.getElementById("confidenceLabel").textContent =
    `Confidence: ${Math.round(data.confidence * 100)}%`;

  const reasonsList = document.getElementById("reasonsList");
  reasonsList.innerHTML = "";

  const reasons = data.reasons || [];
  if (reasons.length === 0) {
    reasonsList.innerHTML = '<div class="reason-item">No specific indicators found.</div>';
  } else {
    reasons.slice(0, 6).forEach((reason) => {
      const div = document.createElement("div");
      div.className = "reason-item";
      div.innerHTML = `<span class="reason-icon">•</span><span>${escapeHtml(reason)}</span>`;
      reasonsList.appendChild(div);
    });
  }
}

function showLoading() {
  hideAll();
  document.getElementById("loadingState").style.display = "block";
  document.getElementById("scanBtn").disabled = true;
}

function showError(message) {
  hideAll();
  const el = document.getElementById("errorState");
  el.textContent = message;
  el.style.display = "block";
  document.getElementById("scanBtn").disabled = false;
}

function hideAll() {
  ["loadingState", "errorState", "resultState"].forEach((id) => {
    document.getElementById(id).style.display = "none";
  });
  document.getElementById("scanBtn").disabled = false;
}

function updateIcon(prediction) {
  const colors = { safe: "#22c55e", suspicious: "#f97316", phishing: "#ef4444" };
  chrome.action.setBadgeBackgroundColor({ color: colors[prediction] || "#64748b" });
}

async function cacheResult(url, data) {
  await chrome.storage.local.set({ [`scan_${btoa(url).slice(0, 50)}`]: { data, ts: Date.now() } });
}

async function getCachedResult(url) {
  if (!url) return null;
  const key = `scan_${btoa(url).slice(0, 50)}`;
  const result = await chrome.storage.local.get(key);
  const entry = result[key];
  // Cache valid for 30 minutes
  if (entry && Date.now() - entry.ts < 30 * 60 * 1000) {
    return entry.data;
  }
  return null;
}

function capitalize(str) {
  return str ? str.charAt(0).toUpperCase() + str.slice(1) : "";
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.appendChild(document.createTextNode(str));
  return div.innerHTML;
}
