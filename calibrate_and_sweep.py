# calibrate_and_sweep.py
"""
Novel Component 2: Calibrated Adaptive Thresholds
- Platt scaling on LR output (sklearn-version-proof)
- Threshold pair sweep
- Output CSV for Pareto analysis
"""
import pickle
import time
import json
import numpy as np
import pandas as pd
import torch
import re
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression as PlattLR
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from learned_trigger import LearnedTrigger
from calibration_wrapper import CalibratedLRWrapper

# STEP 1: LOAD DATA AND SPLIT
print("="*70)
print("STEP 1: Loading data and creating calibration split")
print("="*70)

df = pd.read_parquet("pii_detection_dataset.parquet")
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)
# Split the test set into calibration half and evaluation half
X_cal, X_eval, y_cal, y_eval = train_test_split(
    X_test, y_test, test_size=0.5, random_state=42, stratify=y_test
)
print(f" Calibration set: {len(X_cal)}")
print(f" Evaluation set:  {len(X_eval)}")


# STEP 2: LOAD EXISTING LR AND APPLY PLATT SCALING

print("\n" + "="*70)
print("STEP 2: Applying Platt scaling to Logistic Regression")
print("="*70)

with open('pii_detector_model_v2.pkl', 'rb') as f:
    lr_base = pickle.load(f)
with open('tfidf_vectorizer_v2.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

# Vectorize calibration data
X_cal_vec = vectorizer.transform(X_cal)

#  Platt scaling via manual sigmoid fit (sklearn-version-proof) 
decision_scores = lr_base.decision_function(X_cal_vec).reshape(-1, 1)
platt_model = PlattLR()
platt_model.fit(decision_scores, y_cal)




calibrated_lr = CalibratedLRWrapper(lr_base, platt_model)

# Save calibrated model
with open('pii_detector_model_v2_calibrated.pkl', 'wb') as f:
    pickle.dump(calibrated_lr, f)
print(" Calibrated LR saved: pii_detector_model_v2_calibrated.pkl")

# Compare calibration quality
raw_probs = lr_base.predict_proba(X_cal_vec)[:, 1]
cal_probs = calibrated_lr.predict_proba(X_cal_vec)[:, 1]
print(f"\nRaw LR prob range:  [{raw_probs.min():.4f}, {raw_probs.max():.4f}]")
print(f"Calibrated range:   [{cal_probs.min():.4f}, {cal_probs.max():.4f}]")


# STEP 3: CACHE PER-SAMPLE COMPUTATIONS

print("\n" + "="*70)
print("STEP 3: Caching regex, LR, and BERT outputs on eval set")
print("="*70)

# Load BERT v3 and trigger
print("📥 Loading BERT v3...")
bert_tokenizer = AutoTokenizer.from_pretrained("./pii_bert_model_v3")
bert_model = AutoModelForSequenceClassification.from_pretrained("./pii_bert_model_v3")
bert_model.eval()
print(" BERT v3 loaded.")

print(" Loading learned trigger...")
trigger = LearnedTrigger(threshold=0.55)

regex_patterns = [
    (r'\b\d{3}-\d{2}-\d{4}\b', 'SSN'),
    (r'\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b', 'Credit Card'),
    (r'\b[\w\.-]+@[\w\.-]+\.\w+\b', 'Email'),
    (r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', 'Phone'),
    (r'\b[A-Z]\d{8}\b', 'Passport'),
    (r'\b[A-Z]{1,2}\d{6,8}\b', "Driver's License"),
    (r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b', 'IP Address'),
]

def regex_hit(text):
    for pattern, _ in regex_patterns:
        if re.search(pattern, text):
            return True
    return False

def bert_pred(text):
    inputs = bert_tokenizer(text, return_tensors="pt", truncation=True,
                            max_length=128, padding=True)
    with torch.no_grad():
        out = bert_model(**inputs)
        prob = torch.softmax(out.logits, dim=1)[0][1].item()
    return prob > 0.5, prob

# Precompute per-sample features
cache = []
print(f"Processing {len(X_eval)} samples...")
for i, (text, label) in enumerate(zip(X_eval, y_eval)):
    r_hit = regex_hit(text)
    lr_prob = calibrated_lr.predict_proba(vectorizer.transform([text]))[0][1]
    should_trig, sim, cat = trigger.should_trigger(text)
    b_pred, b_conf = bert_pred(text)
    cache.append({
        'regex_hit': r_hit,
        'lr_prob': lr_prob,
        'should_trigger': should_trig,
        'bert_pred': b_pred,
        'bert_conf': b_conf,
        'true_label': label,
    })
    if (i+1) % 500 == 0:
        print(f"   {i+1}/{len(X_eval)}")

cache_df = pd.DataFrame(cache)
cache_df.to_csv("threshold_eval_cache.csv", index=False)
print("✅ Cache saved: threshold_eval_cache.csv")


# STEP 4: THRESHOLD SWEEP

print("\n" + "="*70)
print("STEP 4: Sweeping threshold pairs")
print("="*70)

# Latency estimates (measured from your v3 runs)
LAT_REGEX = 0.05
LAT_LR = 0.50
LAT_TRIGGER = 3.0
LAT_BERT = 12.0

def simulate(lower, upper):
    """Simulate the cascade for a given (lower, upper) threshold pair."""
    preds = []
    bert_calls = 0
    for _, row in cache_df.iterrows():
        # Layer 1: Regex
        if row['regex_hit']:
            preds.append(1)
            continue
        # Layer 2: LR
        if row['lr_prob'] > upper:
            preds.append(1)
        elif row['lr_prob'] < lower:
            preds.append(0)
        # Layer 3: BERT (with or without trigger)
        else:
            bert_calls += 1
            preds.append(1 if row['bert_pred'] else 0)
    preds = np.array(preds)
    y = cache_df['true_label'].values
    acc = accuracy_score(y, preds)
    prec = precision_score(y, preds, zero_division=0)
    rec = recall_score(y, preds, zero_division=0)
    f1 = f1_score(y, preds, zero_division=0)
    # Latency: base + BERT fraction
    bert_frac = bert_calls / len(cache_df)
    mean_lat = LAT_REGEX + LAT_LR + bert_frac * (LAT_TRIGGER + LAT_BERT)
    return {
        'lower': lower, 'upper': upper,
        'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1,
        'bert_call_fraction': bert_frac,
        'mean_latency_ms': mean_lat,
    }

# Sweep grid
results = []
lower_values = [0.01, 0.02, 0.05, 0.10, 0.15, 0.20]
upper_values = [0.80, 0.85, 0.90, 0.95, 0.98, 0.995]
for lower in lower_values:
    for upper in upper_values:
        if lower >= upper:
            continue
        r = simulate(lower, upper)
        results.append(r)
        print(f"   lower={lower:.3f} upper={upper:.3f} | acc={r['accuracy']*100:.2f}% | f1={r['f1']*100:.2f}% | lat={r['mean_latency_ms']:.2f}ms | bert={r['bert_call_fraction']*100:.1f}%")

df_sweep = pd.DataFrame(results)
df_sweep.to_csv("threshold_sweep_results.csv", index=False)
print("\n Sweep results saved: threshold_sweep_results.csv")


# STEP 5: PICK OPTIMAL OPERATING POINT

print("\n" + "="*70)
print("STEP 5: Optimal operating point selection")
print("="*70)

# Strategy: maximize F1 subject to mean latency < 5 ms
candidates = df_sweep[df_sweep['mean_latency_ms'] < 5.0]
if len(candidates) == 0:
    candidates = df_sweep
best = candidates.loc[candidates['f1'].idxmax()]
print(f"\n Optimal thresholds (max F1 with latency < 5ms):")
print(f"   Lower: {best['lower']:.3f}")
print(f"   Upper: {best['upper']:.3f}")
print(f"   Accuracy:  {best['accuracy']*100:.2f}%")
print(f"   Recall:    {best['recall']*100:.2f}%")
print(f"   Precision: {best['precision']*100:.2f}%")
print(f"   F1:        {best['f1']*100:.2f}%")
print(f"   Latency:   {best['mean_latency_ms']:.2f} ms")
print(f"   BERT calls: {best['bert_call_fraction']*100:.1f}%")

# Save optimal config
with open("optimal_thresholds.json", "w") as f:
    json.dump({
        "lower": float(best['lower']),
        "upper": float(best['upper']),
        "f1": float(best['f1']),
        "mean_latency_ms": float(best['mean_latency_ms']),
    }, f, indent=2)
print("\n Optimal thresholds saved: optimal_thresholds.json")