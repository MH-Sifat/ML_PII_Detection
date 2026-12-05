# train_bert_model.py 
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from datasets import Dataset
import torch
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"

print("=" * 60)
print("STEP 1: Loading the dataset...")
print("=" * 60)

try:
    df = pd.read_parquet("pii_detection_dataset_enhanced.parquet")
    print(" Using enhanced dataset.")
except:
    df = pd.read_parquet("pii_detection_dataset.parquet")
    print(" Using original dataset.")

print(f"Loaded {len(df):,} total samples.")
print(f"Label distribution:\n{df['label'].value_counts()}")

texts = df['text'].tolist()
labels = df['label'].tolist()

print("\n" + "=" * 60)
print("STEP 2: Splitting into Train (80%) and Test (20%)...")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(
    texts, labels, test_size=0.2, random_state=42, stratify=labels
)

print(f" Training samples: {len(X_train):,}")
print(f" Testing samples:  {len(X_test):,}")

print("\n" + "=" * 60)
print("STEP 3: Loading BERT model and tokenizer...")
print("=" * 60)

model_name = "distilbert-base-uncased"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

print(" Model loaded!")

print("\n" + "=" * 60)
print("STEP 4: Tokenizing the dataset...")
print("=" * 60)

def tokenize_function(texts):
    return tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

train_dataset = Dataset.from_dict({"text": X_train, "label": y_train})
test_dataset = Dataset.from_dict({"text": X_test, "label": y_test})

train_dataset = train_dataset.map(lambda x: tokenize_function(x["text"]), batched=True)
test_dataset = test_dataset.map(lambda x: tokenize_function(x["text"]), batched=True)

train_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])
test_dataset.set_format(type='torch', columns=['input_ids', 'attention_mask', 'label'])

print(" Tokenization complete!")

print("\n" + "=" * 60)
print("STEP 5: Training BERT (this will take 15-30 minutes)...")
print("=" * 60)

training_args = TrainingArguments(
    output_dir="./bert_model",
    eval_strategy="epoch",
    save_strategy="epoch",
    num_train_epochs=1,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    learning_rate=2e-5,
    weight_decay=0.01,
    logging_dir="./logs",
    logging_steps=100,
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    report_to="none",
    remove_unused_columns=False,   
)

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    accuracy = accuracy_score(labels, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='binary')
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
)

trainer.train()

print("\n" + "=" * 60)
print("STEP 6: Saving the BERT model...")
print("=" * 60)

model_save_path = "./pii_bert_model"
trainer.save_model(model_save_path)
tokenizer.save_pretrained(model_save_path)

print(f" Model saved to '{model_save_path}'")

print("\n" + "=" * 60)
print("STEP 7: Evaluating on the test set...")
print("=" * 60)

results = trainer.evaluate()
print(f"Test Accuracy: {results['eval_accuracy']*100:.2f}%")
print(f"Test F1 Score: {results['eval_f1']*100:.2f}%")

print("\n ALL DONE! Your BERT model is ready.")
