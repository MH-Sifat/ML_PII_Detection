# evaluate_hard_benchmark.py
"""
Stage 2b: Evaluate the EXISTING cascade on the truly-hard benchmark.
This is the baseline that CAAC must beat.
"""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
# from hybrid_detector import PIIDetectorFramework
# from hybrid_detector_v2 import PIIDetectorV2
from hybrid_detector_v3 import PIIDetectorV3


#  LOAD BENCHMARK 
print("="*70)
print("STAGE 2b: Evaluating Existing Cascade on TRULY HARD Benchmark")
print("="*70)

df = pd.read_csv("truly_hard_benchmark.csv")
print(f" Loaded {len(df)} sentences ({df['label'].sum()} PII, {(1-df['label']).sum()} Safe)")

#  RUN DETECTOR 
print("\n🔍 Running baseline cascade...")
detector = PIIDetectorV3()

predictions = []
confidences = []
layers = []
latencies = []

for i, row in df.iterrows():
    result = detector.detect(row['text'])
    predictions.append(1 if result['is_sensitive'] else 0)
    confidences.append(result['confidence'])
    layers.append(result['layer'])
    latencies.append(result['latency_ms'])
    
    if (i+1) % 25 == 0:
        print(f"   Processed {i+1}/{len(df)}")

df['predicted'] = predictions
df['confidence'] = confidences
df['layer'] = layers
df['latency_ms'] = latencies
df['correct'] = (df['predicted'] == df['label']).astype(int)

#  METRICS 
y_true = df['label']
y_pred = df['predicted']

accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)
cm = confusion_matrix(y_true, y_pred)

print("\n" + "="*70)
print(" BASELINE RESULTS ON TRULY-HARD BENCHMARK")
print("="*70)
print(f"Accuracy:  {accuracy*100:.2f}%")
print(f"Precision: {precision*100:.2f}%")
print(f"Recall:    {recall*100:.2f}%")
print(f"F1 Score:  {f1*100:.2f}%")
print(f"Mean Latency: {df['latency_ms'].mean():.2f} ms")

print(f"\n Confusion Matrix:")
print(f"                 Predicted")
print(f"                 Safe    PII")
print(f"Actual Safe      {cm[0][0]:>4}   {cm[0][1]:>4}")
print(f"       PII       {cm[1][0]:>4}   {cm[1][1]:>4}")

#  LAYER BREAKDOWN 
print("\n Layer Usage:")
for layer, count in df['layer'].value_counts().items():
    layer_df = df[df['layer'] == layer]
    acc = layer_df['correct'].mean() * 100
    print(f"   {layer}: {count} texts (accuracy: {acc:.1f}%)")

#  PII vs SAFE BREAKDOWN 
print("\n Accuracy by Class:")
pii_df = df[df['label'] == 1]
safe_df = df[df['label'] == 0]
print(f"   PII (label=1):  {pii_df['correct'].mean()*100:.2f}% ({pii_df['correct'].sum()}/{len(pii_df)})")
print(f"   Safe (label=0): {safe_df['correct'].mean()*100:.2f}% ({safe_df['correct'].sum()}/{len(safe_df)})")

#  SHOW MISCLASSIFICATIONS 
print("\n False Negatives (PII missed by the cascade):")
fn = df[(df['label'] == 1) & (df['predicted'] == 0)]
if len(fn) == 0:
    print("   None!")
else:
    for _, row in fn.head(15).iterrows():
        print(f"   - [{row['layer']}] conf={row['confidence']:.2f} | {row['text'][:75]}")

print("\n False Positives (Safe flagged as PII):")
fp = df[(df['label'] == 0) & (df['predicted'] == 1)]
if len(fp) == 0:
    print("   None!")
else:
    for _, row in fp.head(15).iterrows():
        print(f"   - [{row['layer']}] conf={row['confidence']:.2f} | {row['text'][:75]}")

#  SAVE RESULTS 
df.to_csv("hard_benchmark_baseline_results.csv", index=False)
print(f"\n Results saved: hard_benchmark_baseline_results.csv")

#  PLOT 
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Confusion matrix
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Safe', 'PII'], yticklabels=['Safe', 'PII'], ax=axes[0])
axes[0].set_title(f'Baseline Cascade on Truly-Hard Benchmark\nAccuracy: {accuracy*100:.1f}%', fontsize=13)
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Actual')

# Layer usage
layer_counts = df['layer'].value_counts()
axes[1].barh(layer_counts.index, layer_counts.values, color=['#2E86AB', '#F39C12', '#8E44AD'][:len(layer_counts)])
axes[1].set_xlabel('Number of Sentences')
axes[1].set_title('Layer Usage on Truly-Hard Benchmark', fontsize=13)
for i, v in enumerate(layer_counts.values):
    axes[1].text(v + 0.5, i, str(v), va='center', fontsize=11)

plt.tight_layout()
plt.savefig("hard_benchmark_baseline.png", dpi=150, bbox_inches='tight')
print(" Plot saved: hard_benchmark_baseline.png")
plt.show()

print("\n" + "="*70)
print(" This is YOUR BASELINE. CAAC must beat these numbers!")
print("="*70)