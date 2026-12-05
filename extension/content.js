// content.js — Runs on every webpage
console.log("[PII Guard] Content script loaded on", location.hostname);

const DEBOUNCE_MS = 800;
let debounceTimers = new WeakMap();

// Send message to background worker
function backendFetch(path, method, body) {
  return new Promise((resolve, reject) => {
    try {
      chrome.runtime.sendMessage(
        { type: "fetch_backend", path, method, body },
        (response) => {
          if (chrome.runtime.lastError) {
            reject(new Error(chrome.runtime.lastError.message));
            return;
          }
          if (response && response.ok) resolve(response.data);
          else reject(new Error(response ? response.error : "No response"));
        }
      );
    } catch (err) {
      reject(err);
    }
  });
}

// Find all editable elements
function findEditableElements() {
  const selectors = [
    'textarea',
    'input[type="text"]',
    'input[type="search"]',
    '[contenteditable="true"]',
    '[contenteditable=""]',
    '[contenteditable]',
    '[role="textbox"]',
  ];
  try {
    return document.querySelectorAll(selectors.join(','));
  } catch (e) {
    return [];
  }
}

function getText(el) {
  try {
    if (el.tagName === "TEXTAREA" || el.tagName === "INPUT") {
      return el.value || "";
    }
    return el.innerText || el.textContent || "";
  } catch (e) {
    return "";
  }
}

async function detectPII(text) {
  if (!text || text.trim().length < 5) return null;
  try {
    const result = await backendFetch("/detect", "POST", {
      text: text.slice(0, 500),
      user_id: "default",
      site: location.hostname,
    });
    return result;
  } catch (err) {
    console.warn("[PII Guard] Detection failed:", err.message);
    return null;
  }
}

function showWarning(el, result, onDecision) {
  try {
    removeWarning(el);

    const banner = document.createElement("div");
    banner.className = "pii-guard-banner";
    banner.innerHTML = `
      <div class="pii-guard-content">
        <span class="pii-guard-icon">⚠️</span>
        <div class="pii-guard-text">
          <strong>Sensitive data detected</strong>
          <div class="pii-guard-sub">${result.layer} · ${(result.confidence * 100).toFixed(0)}%</div>
        </div>
        <div class="pii-guard-actions">
          <button class="pii-guard-edit">Edit</button>
          <button class="pii-guard-post">Post Anyway</button>
          <button class="pii-guard-close">×</button>
        </div>
      </div>
    `;

    banner.querySelector(".pii-guard-edit").onclick = () => { removeWarning(el); onDecision("edited", result); };
    banner.querySelector(".pii-guard-post").onclick = () => { removeWarning(el); onDecision("posted_anyway", result); };
    banner.querySelector(".pii-guard-close").onclick = () => removeWarning(el);

    const rect = el.getBoundingClientRect();
    banner.style.position = "fixed";
    banner.style.top = `${rect.bottom + 8}px`;
    banner.style.left = `${Math.max(10, rect.left)}px`;
    banner.style.zIndex = "2147483647";

    document.body.appendChild(banner);
    el.__piiBanner = banner;
  } catch (err) {
    console.warn("[PII Guard] Show warning failed:", err.message);
  }
}

function removeWarning(el) {
  try {
    if (el.__piiBanner) {
      el.__piiBanner.remove();
      el.__piiBanner = null;
    }
  } catch (e) {}
}

async function logDecision(text, result, action) {
  try {
    await backendFetch("/log", "POST", {
      user_id: "default",
      site: location.hostname,
      text: text.slice(0, 200),
      result,
      user_action: action,
    });
  } catch (err) {
    console.warn("[PII Guard] Logging failed:", err.message);
  }
}

function attachListeners(el) {
  if (!el || el.__piiGuardAttached) return;
  el.__piiGuardAttached = true;

  const runDetection = () => {
    clearTimeout(debounceTimers.get(el));
    const t = setTimeout(async () => {
      const text = getText(el);
      const result = await detectPII(text);
      if (result && result.is_sensitive && result.confidence > 0.7) {
        showWarning(el, result, (action, r) => logDecision(text, r, action));
      } else {
        removeWarning(el);
      }
    }, DEBOUNCE_MS);
    debounceTimers.set(el, t);
  };

  el.addEventListener("input", runDetection);
  el.addEventListener("keyup", runDetection);
  el.addEventListener("paste", () => setTimeout(runDetection, 100));
}

// Observe DOM changes
try {
  const observer = new MutationObserver(() => {
    try {
      findEditableElements().forEach(attachListeners);
    } catch (e) {}
  });

  observer.observe(document.body, { childList: true, subtree: true });
  findEditableElements().forEach(attachListeners);
} catch (e) {
  console.warn("[PII Guard] Observer setup failed:", e);
}

console.log("[PII Guard] Active.");