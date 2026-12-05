// background.js — Service worker
const BACKEND = "http://localhost:5000";

chrome.runtime.onInstalled.addListener(() => {
  chrome.alarms.create("monthlyReport", { periodInMinutes: 60 * 24 * 30 });
  console.log("PII Guard installed.");
});

chrome.alarms.onAlarm.addListener(async (alarm) => {
  if (alarm.name === "monthlyReport") {
    await generateMonthlyReport();
  }
});

// Message router: content script → background → backend
chrome.runtime.onMessage.addListener((msg, sender, sendResponse) => {
  console.log("[PII Guard BG] Received:", msg.type);

  if (msg.type === "fetch_backend") {
    (async () => {
      try {
        const url = `${BACKEND}${msg.path}`;
        console.log("[PII Guard BG] Fetching:", url);
        const resp = await fetch(url, {
          method: msg.method || "GET",
          headers: { "Content-Type": "application/json" },
          body: msg.body ? JSON.stringify(msg.body) : undefined,
        });
        if (!resp.ok) {
          console.error("[PII Guard BG] HTTP error:", resp.status);
          sendResponse({ ok: false, error: `HTTP ${resp.status}` });
          return;
        }
        const data = await resp.json();
        console.log("[PII Guard BG] Got response:", data);
        sendResponse({ ok: true, data });
      } catch (err) {
        console.error("[PII Guard BG] Fetch failed:", err.message);
        sendResponse({ ok: false, error: err.message });
      }
    })();
    return true;
  }

  if (msg.type === "generate_report") {
    generateMonthlyReport();
    sendResponse({ status: "ok" });
    return true;
  }
});

async function generateMonthlyReport() {
  try {
    const resp = await fetch(`${BACKEND}/report?user_id=default&days=30`);
    const report = await resp.json();
    console.log("[PII Guard BG] Report:", report);

    if (report.risk_level === "HIGH" || report.risk_level === "MODERATE") {
      const notifId = "monthly_" + Date.now();
      chrome.notifications.create(notifId, {
        type: "basic",
        // Inline base64 icon — works without any file
        iconUrl: "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=",
        title: `PII Guard Report: ${report.risk_level} Risk`,
        message: report.message,
        priority: 2,
        requireInteraction: true,
      }, (createdId) => {
        if (chrome.runtime.lastError) {
          console.error("[PII Guard BG] Notification FAILED:", chrome.runtime.lastError.message);
        } else {
          console.log("[PII Guard BG] Notification created:", createdId);
        }
      });
    }
  } catch (err) {
    console.error("[PII Guard BG] Report generation failed:", err);
  }
}