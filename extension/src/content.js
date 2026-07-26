/**
 * PhishGuard AI — Content Script
 * Injects a warning banner on high-risk pages.
 */

(async () => {
  const url = window.location.href;
  if (url.startsWith("chrome://") || url.startsWith("chrome-extension://")) return;

  // Request scan result from background
  const result = await chrome.runtime.sendMessage({ type: "SCAN_URL", url });
  if (!result) return;

  if (result.prediction === "phishing" && result.risk_score >= 70) {
    injectWarningBanner(result);
  }
})();

function injectWarningBanner(result) {
  if (document.getElementById("phishguard-banner")) return;

  const banner = document.createElement("div");
  banner.id = "phishguard-banner";
  banner.style.cssText = `
    position: fixed;
    top: 0;
    left: 0;
    right: 0;
    z-index: 2147483647;
    background: #7f1d1d;
    color: #fecaca;
    padding: 12px 20px;
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    font-size: 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    box-shadow: 0 2px 8px rgba(0,0,0,0.5);
    border-bottom: 2px solid #ef4444;
  `;

  const topReason = result.reasons?.[0] || "Phishing indicators detected";

  banner.innerHTML = `
    <div style="display:flex;align-items:center;gap:10px">
      <span style="font-size:20px">🚨</span>
      <div>
        <strong>PhishGuard AI Warning — Risk Score: ${result.risk_score}/100</strong>
        <div style="font-size:12px;opacity:0.85;margin-top:2px">${escapeHtml(topReason)}</div>
      </div>
    </div>
    <button id="phishguard-dismiss" style="
      background:transparent;border:1px solid #fca5a5;color:#fca5a5;
      padding:4px 12px;border-radius:4px;cursor:pointer;font-size:12px;
    ">Dismiss</button>
  `;

  document.body.prepend(banner);
  document.getElementById("phishguard-dismiss").onclick = () => banner.remove();
}

function escapeHtml(str) {
  const div = document.createElement("div");
  div.appendChild(document.createTextNode(str));
  return div.innerHTML;
}
