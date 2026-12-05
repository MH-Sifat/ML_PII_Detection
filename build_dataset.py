# build_dataset.py
import pandas as pd
from datasets import load_dataset
import os

# Suppress the symlink warnings for cleaner output
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

print("=" * 60)
print("STEP 1: Loading PII Dataset (Sensitive) - NVIDIA Nemotron")
print("=" * 60)

# Load the dataset (it defaults to 100,000 samples)
pii_dataset = load_dataset("nvidia/Nemotron-PII", split="train")
df_pii = pd.DataFrame(pii_dataset)

# Keep only text, and take EXACTLY the first 50,000 rows
df_pii = df_pii[['text']].head(50000).copy()
df_pii['label'] = 1  # 1 = Sensitive

print(f" Loaded {len(df_pii):,} PII samples.")

print("\n" + "=" * 60)
print("STEP 2: Loading Non-PII Dataset (Safe) - Wikipedia Sentences")
print("=" * 60)

# This dataset works 100% without deprecated scripts!
safe_dataset = load_dataset("sentence-transformers/wikipedia-en-sentences", split="train")

# Convert to DataFrame and sample exactly 50,000 clean sentences
df_safe = pd.DataFrame(safe_dataset)
df_safe = df_safe[['sentence']].head(50000).copy()  # The column is named 'sentence'
df_safe.rename(columns={'sentence': 'text'}, inplace=True)  # Rename to match PII column
df_safe['label'] = 0  # 0 = Safe

print(f" Loaded {len(df_safe):,} Non-PII sentences.")

print("\n" + "=" * 60)
print("STEP 3: Merging, Shuffling, and Saving")
print("=" * 60)

# Merge the datasets
df_final = pd.concat([df_pii, df_safe], ignore_index=True)

# Shuffle thoroughly
df_final = df_final.sample(frac=1, random_state=42).reset_index(drop=True)

# Save
output_path = "pii_detection_dataset.parquet"
df_final.to_parquet(output_path, index=False)

print(f"\n SUCCESS! Dataset saved as '{output_path}'")
print(f"Total samples: {len(df_final):,}")
print(f"Label distribution:\n{df_final['label'].value_counts()}")

# Preview
print("\n Random samples from your dataset:")
print(df_final.sample(5).to_string())