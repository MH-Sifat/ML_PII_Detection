# stage1_baseline.py
"""
Stage 1: Run the existing hybrid detector on the test set
and log every prediction with telemetry.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from hybrid_detector import PIIDetectorFramework
from telemetry_logger import TelemetryLogger

#  LOAD DATA 
print("="*60)
print("STAGE 1: Baseline Telemetry Logging")
print("="*60)

df = pd.read_parquet("pii_detection_dataset.parquet")
print(f" Loaded {len(df):,} samples.")

# Same split as training (random_state=42 ensures reproducibility)
X_train, X_test, y_train, y_test = train_test_split(
    df['text'], df['label'], test_size=0.2, random_state=42, stratify=df['label']
)

# Use a smaller sample for speed (BERT is slow on CPU)
# Change this to None to use the full test set
SAMPLE_SIZE = 500
if SAMPLE_SIZE:
    X_test = X_test.head(SAMPLE_SIZE)
    y_test = y_test.head(SAMPLE_SIZE)
    print(f" Using {SAMPLE_SIZE} samples for speed.")

# ---------- INITIALIZE ----------
print("\n Initializing detector...")
detector = PIIDetectorFramework()
logger = TelemetryLogger(log_path="stage1_baseline_log.csv")

# ---------- RUN & LOG ----------
print(f"\n Running detection on {len(X_test)} samples...")

for i, (text, true_label) in enumerate(zip(X_test, y_test)):
    result = detector.detect(text)
    logger.log(text, true_label, result)
    
    if (i + 1) % 50 == 0:
        print(f"   Processed {i+1}/{len(X_test)} samples...")

# ---------- SAVE & SUMMARIZE ----------
df_log = logger.save()
logger.summary()