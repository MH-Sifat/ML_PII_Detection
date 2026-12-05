# retrain_bert_v3.py
"""
Stage 5: Retrain BERT with balanced data:
- Surface PII: 25,000 from Nemotron-PII (all sensitive)
- Implicit PII: ~210 validated implicit-PII sentences (expanded 3x to ~630)
- Safe: 45,000 Wikipedia + ~210 validated safe controls

Total: ~70,840 samples (~25,630 PII, ~45,210 Safe)
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from datasets import Dataset, load_dataset
import torch
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

print("="*70)
print("STAGE 5: Retraining BERT with Balanced Data")
print("="*70)


# PART 1: LOAD SURFACE PII (Nemotron-PII — all sensitive)

print("\n Loading Nemotron-PII (surface PII)...")
nemotron = load_dataset("nvidia/Nemotron-PII", split="train")
df_nemotron = pd.DataFrame(nemotron)
df_nemotron = df_nemotron[["text"]].head(25000).copy()
df_nemotron["label"] = 1
print(f"   Loaded {len(df_nemotron):,} surface PII samples")


# PART 2: LOAD VALIDATED IMPLICIT PII

print("\n📥 Loading validated implicit PII...")
df_implicit = pd.read_csv("implicit_pii_validated.csv")
print(f"   Validated dataset: {len(df_implicit)} rows")

df_implicit_pii = df_implicit[df_implicit["label"] == 1][["text"]].copy()
df_implicit_pii["label"] = 1
print(f"   Implicit PII (label=1): {len(df_implicit_pii)}")

# Expand via duplication (in production, use LLM paraphrasing)
df_implicit_pii_expanded = pd.concat([df_implicit_pii] * 3, ignore_index=True)
print(f"   Expanded to {len(df_implicit_pii_expanded)} samples via 3x duplication")

# PART 3: LOAD SAFE DATA

print("\n Loading safe data...")

#  Safe from validated dataset 
df_implicit_safe = df_implicit[df_implicit["label"] == 0][["text"]].copy()
df_implicit_safe["label"] = 0
print(f"   Validated safe controls: {len(df_implicit_safe)}")

#  Wikipedia safe 
wiki = load_dataset("sentence-transformers/wikipedia-en-sentences", split="train")
df_wiki = pd.DataFrame(wiki)
df_wiki = df_wiki[["sentence"]].head(45000).copy()
df_wiki = df_wiki.rename(columns={"sentence": "text"})
df_wiki["label"] = 0
print(f"   Wikipedia safe: {len(df_wiki):,}")

df_safe = pd.concat([df_implicit_safe, df_wiki], ignore_index=True)
print(f"   Total safe samples: {len(df_safe):,}")

# PART 4: MERGE AND SHUFFLE

print("\n" + "="*70)
print("MERGING ALL DATA")
print("="*70)

df_all = pd.concat(
    [df_nemotron, df_implicit_pii_expanded, df_safe],
    ignore_index=True
)
df_all = df_all.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"Final dataset shape: {df_all.shape}")
print(f"   PII (label=1):  {df_all['label'].sum():,}")
print(f"   Safe (label=0): {(1-df_all['label']).sum():,}")

# PART 5: TRAIN/TEST SPLIT

texts = df_all["text"].tolist()
labels = df_all["label"].tolist()

X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.15, random_state=42, stratify=labels
)
print(f"\n Train: {len(X_train):,} | Test: {len(X_test):,}")

# PART 6: TOKENIZE

print("\n Tokenizing...")
model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)

def tokenize(batch):
    return tokenizer(
        batch["text"],
        padding="max_length",
        truncation=True,
        max_length=128
    )

train_ds = Dataset.from_dict({"text": X_train, "label": y_train})
test_ds = Dataset.from_dict({"text": X_test, "label": y_test})

train_ds = train_ds.map(tokenize, batched=True)
test_ds = test_ds.map(tokenize, batched=True)

train_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])
test_ds.set_format("torch", columns=["input_ids", "attention_mask", "label"])
print("   Tokenization complete!")

# PART 7: LOAD FRESH BERT AND TRAIN

print("\n Loading fresh DistilBERT...")
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

training_args = TrainingArguments(
    output_dir="./bert_model_v3",
    eval_strategy="epoch",
    save_strategy="epoch",
    num_train_epochs=2,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=32,
    learning_rate=2e-5,
    weight_decay=0.01,
    logging_steps=200,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    report_to="none",
    remove_unused_columns=False,
    save_total_limit=1,
)

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def compute_metrics(eval_pred):
    preds, labels = eval_pred
    preds = np.argmax(preds, axis=1)
    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")
    return {"accuracy": acc, "precision": p, "recall": r, "f1": f1}

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=test_ds,
    compute_metrics=compute_metrics,
)

print("\n Starting training (GPU recommended — ~30 min on GPU, ~8h on CPU)...")
trainer.train()

# PART 8: SAVE MODEL

trainer.save_model("./pii_bert_model_v3")
tokenizer.save_pretrained("./pii_bert_model_v3")
print("\n Model saved: ./pii_bert_model_v3")


# PART 9: FINAL EVALUATION

results = trainer.evaluate()
print("\n" + "="*70)
print(" FINAL EVALUATION RESULTS (on held-out test set)")
print("="*70)
print(f"   Accuracy:  {results['eval_accuracy']*100:.2f}%")
print(f"   Precision: {results['eval_precision']*100:.2f}%")
print(f"   Recall:    {results['eval_recall']*100:.2f}%")
print(f"   F1:        {results['eval_f1']*100:.2f}%")
print("="*70)
print("\n DONE! Next: update hybrid_detector_v3.py to use ./pii_bert_model_v3")