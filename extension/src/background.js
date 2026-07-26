/**
 * PhishGuard AI — Background Service Worker
 * Monitors tab navigation and auto-scans URLs.
 */

const API_BASE = "http://localhost:8000/api/v1";
const SCAN_CACHE = new Map(); // url -> { result, timestamp }
const CACHE_TTL = 30 * 60 * 1000; // 30 minutes

// Auto-scan on tab navigation
chrome.tabs.onUpdated.addListener(async (tabId, changeInfo, tab) => {
  if (changeInfo.status !== "complete" || !tab.url) return;
  if (tab.url.startsWith("chrome://") || tab.url.startsWith("chrome-extension://")) return;

  const result = await scanUrl(tab.url);
  if (!result) return;

  // Update badge
  const { prediction, risk_score } = result;
  const badgeColors = { safe: "#22c55e", suspicious: "#f97316", phishing: "#ef4444" };
  const badgeText = { safe: "✓", suspicious: "!", phishing: "✗" };

  chrome.action.setBadgeText({ tabId, text: String(risk_score) });
  chrome.action.setBadgeBackgroundColor({
    tabId,
    color: badgeColors[prediction] || "#64748b",
  });

  // Alert on phishing
  if (prediction === "phishing" && risk_score >= 80) {
    chrome.notifications.create({
      type: "basic",
      iconUrl: "icons/icon48.png",
      title: "⚠️ PhishGuard AI Warning",
      message: `High-risk URL detected! Risk score: ${risk_score}/100\n${tab.url.slice(0, 80)}`,
      priority: 2,
    });
  }
});

async function scanUrl(url) {
  // Check cache
  const cached = SCAN_CACHE.get(url);
  if (cached && Date.now() - cached.timestamp < CACHE_TTL) {
    return cached.result;
  }

  try {
    const response = await fetch(`${API_BASE}/url/scan`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ url }),
    });
    if (!response.ok) return null;
    const result = await response.json();
    SCAN_CACHE.set(url, { result, timestamp: Date.now() });
    return result;
  } catch {
    return null;
  }
}

// Handle messages from popup/content scripts
chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.type === "SCAN_URL") {
    scanUrl(message.url).then(sendResponse);
    return true; // Keep channel open for async response
  }
});
