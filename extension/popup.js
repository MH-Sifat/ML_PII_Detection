const BACKEND = "http://localhost:5000";
const statusEl = document.getElementById("status");
const reportEl = document.getElementById("report");

// Check backend health
fetch(`${BACKEND}/health`)
  .then((r) => r.json())
  .then((d) => {
    statusEl.className = "status ok";
    statusEl.textContent = "✅ Backend connected";
  })
  .catch(() => {
    statusEl.className = "status err";
    statusEl.textContent = "❌ Backend offline. Run `python server.py`.";
  });

document.getElementById("viewReport").onclick = async () => {
  reportEl.textContent = "Loading...";
  try {
    const r = await fetch(`${BACKEND}/report?user_id=default&days=30`);
    const data = await r.json();
    reportEl.textContent = `
Risk Level: ${data.risk_level}
Risk Score: ${data.risk_score}%

Total interactions: ${data.total_interactions}
PII warnings shown: ${data.warnings_shown}
Risky posts: ${data.risky_posts}
Edited after warning: ${data.edited_after_warning}

${data.message}
    `.trim();
  } catch (e) {
    reportEl.textContent = "Failed to load report.";
  }
};