# backend/server.py
"""
Flask API server that wraps the CAAC PII detector.
Runs on http://localhost:5000
"""
import sys
import os
import sqlite3
import json
from datetime import datetime

# Change working directory to project root BEFORE imports
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)
sys.path.insert(0, PROJECT_ROOT)

print(f" Working directory set to: {os.getcwd()}")

from flask import Flask, request, jsonify
from flask_cors import CORS

from hybrid_detector_v3 import PIIDetectorV3

app = Flask(__name__)
CORS(app)

# Initialize detector once at startup
print("="*70)
print("Starting PII Detection API Server...")
print("="*70)
detector = PIIDetectorV3()
print(" Detector ready.")

# Database lives in project root
DB_PATH = os.path.join(PROJECT_ROOT, "pii_logs.db")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            site TEXT,
            text_preview TEXT,
            is_sensitive INTEGER,
            confidence REAL,
            layer TEXT,
            user_action TEXT,
            risk_weight REAL
        )
    """)
    conn.commit()
    conn.close()


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "detector_loaded": detector is not None})


@app.route("/detect", methods=["POST"])
def detect():
    data = request.get_json()
    text = data.get("text", "").strip()
    if not text:
        return jsonify({"error": "empty text"}), 400
    result = detector.detect(text)
    return jsonify({
        "is_sensitive": bool(result["is_sensitive"]),
        "confidence": float(result["confidence"]),
        "layer": str(result["layer"]),
    })


@app.route("/log", methods=["POST"])
def log_event():
    data = request.get_json()
    result = data.get("result", {})
    action = data.get("user_action", "unknown")
    is_sensitive = result.get("is_sensitive", False)
    conf = result.get("confidence", 0.0)

    if not is_sensitive:
        risk_weight = 0.0
    elif action == "posted_anyway":
        risk_weight = 1.0 * conf
    elif action == "edited":
        risk_weight = 0.3 * conf
    else:
        risk_weight = 0.0

    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        INSERT INTO events
        (user_id, timestamp, site, text_preview, is_sensitive,
         confidence, layer, user_action, risk_weight)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        data.get("user_id", "default"),
        datetime.utcnow().isoformat(),
        data.get("site", "unknown"),
        data.get("text", "")[:200],
        int(is_sensitive),
        conf,
        result.get("layer", "unknown"),
        action,
        risk_weight,
    ))
    conn.commit()
    conn.close()
    return jsonify({"status": "logged"})


@app.route("/report", methods=["GET"])
def report():
    user_id = request.args.get("user_id", "default")
    days = int(request.args.get("days", 30))

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    rows = conn.execute("""
        SELECT * FROM events
        WHERE user_id = ?
        ORDER BY timestamp DESC
        LIMIT 1000
    """, (user_id,)).fetchall()
    conn.close()

    total = len(rows)
    warnings = sum(1 for r in rows if r["is_sensitive"] == 1)
    posted_anyway = sum(1 for r in rows if r["user_action"] == "posted_anyway" and r["is_sensitive"] == 1)
    edited = sum(1 for r in rows if r["user_action"] == "edited" and r["is_sensitive"] == 1)
    risk_score = (posted_anyway / total * 100) if total > 0 else 0.0

    if risk_score < 5:
        risk_level = "LOW"
    elif risk_score < 15:
        risk_level = "MODERATE"
    else:
        risk_level = "HIGH"

    return jsonify({
        "user_id": user_id,
        "period_days": days,
        "total_interactions": total,
        "warnings_shown": warnings,
        "risky_posts": posted_anyway,
        "edited_after_warning": edited,
        "risk_score": round(risk_score, 2),
        "risk_level": risk_level,
        "message": _build_message(risk_level, posted_anyway, edited, warnings),
    })


def _build_message(level, posted, edited, warnings):
    if level == "HIGH":
        return (f" Your data-sharing behavior is risky. You ignored "
                f"{posted} PII warnings this month. This can lead to identity "
                f"theft. Try editing your content before posting.")
    if level == "MODERATE":
        return (f" You ignored {posted} warnings and edited {edited} posts "
                f"this month. Consider being more cautious.")
    return (f" Good job! You handled {warnings} PII warnings well this month.")


if __name__ == "__main__":
    init_db()
    print(f" Database: {DB_PATH}")
    print(" Server: http://localhost:5000")
    app.run(host="127.0.0.1", port=5000, debug=False)