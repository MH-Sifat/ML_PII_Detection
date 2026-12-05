# validate_annotations.py
"""
Validate the annotated implicit-PII dataset.
- Compute Fleiss' Kappa (inter-annotator agreement)
- Resolve disagreements via majority vote
- Produce validated dataset for training
"""
import pandas as pd
import numpy as np
from statsmodels.stats.inter_rater import fleiss_kappa, aggregate_raters

#  LOAD 
df = pd.read_csv("implicit_pii_candidates.csv")
print("="*70)
print("ANNOTATION VALIDATION REPORT")
print("="*70)
print(f"Total rows: {len(df)}")

# Rename for clarity
df = df.rename(columns={"annotator_1": "A1", "annotator_2": "A2", "annotator_3": "A3"})

#  DATA QUALITY CHECKS 
print("\n📋 Data Quality Check:")
missing = df[["A1", "A2", "A3"]].isnull().sum().sum()
print(f"   Missing labels: {missing}")
print(f"   Label values used: {sorted(set(df[['A1','A2','A3']].values.flatten()))}")

# Ensure integer type
df["A1"] = df["A1"].astype(int)
df["A2"] = df["A2"].astype(int)
df["A3"] = df["A3"].astype(int)

#  AGREEMENT 
print("\n" + "="*70)
print("INTER-ANNOTATOR AGREEMENT")
print("="*70)

# Count agreement patterns
df["all_agree"] = (df["A1"] == df["A2"]) & (df["A2"] == df["A3"])
print(f"Rows where all 3 annotators agree: {df['all_agree'].sum()} / {len(df)} ({df['all_agree'].mean()*100:.1f}%)")
print(f"Rows with disagreement: {(~df['all_agree']).sum()}")

# Fleiss' Kappa
# Build matrix: rows = items, cols = [count_label0, count_label1]
ratings = np.zeros((len(df), 2), dtype=int)
for i, row in df.iterrows():
    labels = [row["A1"], row["A2"], row["A3"]]
    ratings[i, 0] = labels.count(0)
    ratings[i, 1] = labels.count(1)

kappa = fleiss_kappa(ratings, method='fleiss')
print(f"\n📊 Fleiss' Kappa: {kappa:.4f}")

if kappa >= 0.80:
    interp = "Almost perfect agreement "
elif kappa >= 0.60:
    interp = "Substantial agreement "
elif kappa >= 0.40:
    interp = "Moderate agreement "
else:
    interp = "Poor agreement "
print(f"   Interpretation: {interp}")

#  MAJORITY VOTE + ADJUDICATION 
print("\n" + "="*70)
print("RESOLVING DISAGREEMENTS")
print("="*70)

def majority_vote(row):
    votes = [row["A1"], row["A2"], row["A3"]]
    return int(round(sum(votes) / 3))  # Majority wins

df["final_label"] = df.apply(majority_vote, axis=1)

# For rows with all 3 disagreeing (0-1 split can't happen with 3 voters unless 2-1)
# Adjudication is automatic via majority (2 out of 3 wins)
unanimous = (df["A1"] == df["A2"]) & (df["A2"] == df["A3"])
split = ~unanimous

print(f"Rows resolved by unanimous agreement: {unanimous.sum()}")
print(f"Rows resolved by majority vote (2-1): {split.sum()}")

print("\n Rows with annotator disagreements (2-1 majority):")
disagree_df = df[split][["id", "text", "category", "A1", "A2", "A3", "final_label"]]
print(disagree_df.to_string(index=False))

#  COMPARE WITH ORIGINAL GOLD LABELS 
print("\n" + "="*70)
print("ANNOTATORS VS. ORIGINAL GOLD LABELS")
print("="*70)

gold_mismatch = df[df["final_label"] != df["gold_label"]]
print(f"Total mismatches: {len(gold_mismatch)} / {len(df)} ({len(gold_mismatch)/len(df)*100:.1f}%)")
print(f"   Original gold=1, Annotators=0: {len(gold_mismatch[gold_mismatch['gold_label']==1])}")
print(f"   Original gold=0, Annotators=1: {len(gold_mismatch[gold_mismatch['gold_label']==0])}")

print("\n Sample of cases where annotators overrode the original gold label:")
for _, row in gold_mismatch.head(10).iterrows():
    print(f"   id={row['id']} | gold={row['gold_label']} → final={row['final_label']}")
    print(f"      Text: {row['text'][:80]}")

# ---------- SAVE VALIDATED DATASET ----------
validated = df[["id", "text", "category", "final_label"]].copy()
validated = validated.rename(columns={"final_label": "label"})
validated.to_csv("implicit_pii_validated.csv", index=False)

print("\n" + "="*70)
print(" VALIDATED DATASET SAVED")
print("="*70)
print(f"File: implicit_pii_validated.csv")
print(f"Total sentences: {len(validated)}")
print(f"  PII (label=1): {validated['label'].sum()}")
print(f"  Safe (label=0): {(1-validated['label']).sum()}")
print(f"\nBy category:")
for cat in validated['category'].unique():
    sub = validated[validated['category'] == cat]
    print(f"  {cat}: {len(sub)} ({sub['label'].sum()} PII, {(1-sub['label']).sum()} Safe)")