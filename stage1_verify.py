# stage1_verify.py
"""
Verify baseline accuracy on a larger, stratified sample.
Also examine whether Layer 3 (BERT) is contributing anything.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from hybrid_detector import PIIDetectorFramework
from telemetry_logger import TelemetryLogger

# Load data
df = pd.read_parquet("pii_detection_dataset.parquet")
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)

# Use 2000 samples (still fast, but more representative)
X_test = X_test.head(2000)
y_test = y_test.head(2000)
print(f" Testing on {len(X_test)} samples...")

detector = PIIDetectorFramework()
logger = TelemetryLogger(log_path="stage1_verify_log.csv")

for i, (text, true_label) in enumerate(zip(X_test, y_test)):
    result = detector.detect(text)
    logger.log(text, true_label, result)
    if (i+1) % 500 == 0:
        print(f"   Processed {i+1}/{len(X_test)}")

df_log = logger.save()

#  DEEP ANALYSIS 
print("\n" + "="*70)
print(" DETAILED BASELINE ANALYSIS")
print("="*70)

# 1. Accuracy by subset
print("\n Accuracy by Subset:")
for subset in ['safe', 'easy', 'hard']:
    sub = df_log[df_log['subset'] == subset]
    if len(sub) > 0:
        acc = sub['correct'].mean() * 100
        print(f"   {subset:<6}: {acc:>6.2f}% ({sub['correct'].sum()}/{len(sub)})")

# 2. Layer contribution to final decisions
print("\n Layer Contribution:")
layer_stats = df_log.groupby('layer').agg(
    count=('correct', 'size'),
    accuracy=('correct', 'mean'),
    mean_latency=('latency_ms', 'mean')
).round(2)
print(layer_stats)

# 3. Where does BERT actually matter?
print("\n Cases Handled by BERT:")
bert_cases = df_log[df_log['layer'] == 'BERT (Deep Learning)']
if len(bert_cases) > 0:
    print(f"   Total: {len(bert_cases)}")
    print(f"   Accuracy on BERT-handled cases: {bert_cases['correct'].mean()*100:.2f}%")
    print(f"   Mean latency: {bert_cases['latency_ms'].mean():.2f} ms")
    print(f"   Subset breakdown:")
    for subset, count in bert_cases['subset'].value_counts().items():
        print(f"      {subset}: {count}")

# 4. Errors (misclassifications)
print("\n Misclassifications:")
errors = df_log[df_log['correct'] == 0]
if len(errors) == 0:
    print("   None! (Perfect accuracy on this sample)")
else:
    print(f"   Total: {len(errors)}")
    for _, row in errors.head(10).iterrows():
        print(f"   - True: {row['true_label']} | Pred: {row['predicted']} | Layer: {row['layer']}")
        print(f"     Text: {row['text'][:80]}...")

# 5. Accuracy vs Latency Summary
print("\n Latency Statistics:")
print(f"   Mean:   {df_log['latency_ms'].mean():.2f} ms")
print(f"   Median: {df_log['latency_ms'].median():.2f} ms")
print(f"   Max:    {df_log['latency_ms'].max():.2f} ms")
print(f"   95th percentile: {df_log['latency_ms'].quantile(0.95):.2f} ms")