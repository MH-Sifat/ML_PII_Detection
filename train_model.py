""" 1st version but has some error in catching sensitive text
# train_model.py

import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import os

# 1. LOAD YOUR PERFECT DATASET
print("=" * 60)
print("STEP 1: Loading the dataset...")
print("=" * 60)

df = pd.read_parquet("pii_detection_dataset.parquet")
print(f" Loaded {len(df):,} total samples.")
print(f"Label distribution:\n{df['label'].value_counts()}")

# 2. SPLIT INTO TRAINING AND TEST SETS
print("\n" + "=" * 60)
print("STEP 2: Splitting into Train (80%) and Test (20%)...")
print("=" * 60)

X = df['text']  # The raw text
y = df['label']  # The labels (0 = Safe, 1 = Sensitive)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f" Training samples: {len(X_train):,}")
print(f" Testing samples:  {len(X_test):,}")

# 3. CONVERT TEXT TO NUMBERS (TF-IDF VECTORIZER)
print("\n" + "=" * 60)
print("STEP 3: Converting text to numbers using TF-IDF...")
print("=" * 60)

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),        # Single words AND two-word phrases
    max_features=20000,        # Use the top 20,000 most important features
    stop_words='english',      # Remove common words like 'the', 'is'
    lowercase=True,
    strip_accents='unicode'
)

# Learn the vocabulary from the TRAINING data ONLY
X_train_vectorized = vectorizer.fit_transform(X_train)

# Transform the test data using the SAME vocabulary
X_test_vectorized = vectorizer.transform(X_test)

print(f" Training data shape: {X_train_vectorized.shape}")
print(f" Test data shape:     {X_test_vectorized.shape}")

# 4. TRAIN THE MODEL
print("\n" + "=" * 60)
print("STEP 4: Training the Logistic Regression model...")
print("=" * 60)

model = LogisticRegression(
    C=1.0,                    # Regularization strength
    max_iter=1000,            # Maximum iterations to converge
    solver='liblinear',       # Works well for text data
    random_state=42
)

model.fit(X_train_vectorized, y_train)
print(" Model training complete!")

# 5. EVALUATE THE MODEL
print("\n" + "=" * 60)
print("STEP 5: Evaluating the model on the test set...")
print("=" * 60)

y_pred = model.predict(X_test_vectorized)
y_proba = model.predict_proba(X_test_vectorized)[:, 1]  # Confidence scores

accuracy = accuracy_score(y_test, y_pred)
print(f" Overall Accuracy: {accuracy * 100:.2f}%")

print("\n Detailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Safe (0)', 'Sensitive (1)']))

print("\n Confusion Matrix (rows=actual, cols=predicted):")
print(confusion_matrix(y_test, y_pred))

# 6. FIND A FEW MISTAKES TO UNDERSTAND THE MODEL'S WEAKNESSES
print("\n" + "=" * 60)
print("STEP 6: Analyzing a few predictions...")
print("=" * 60)

# Create a DataFrame with predictions and confidence scores
results = pd.DataFrame({
    'text': X_test,
    'true_label': y_test,
    'predicted': y_pred,
    'confidence': y_proba
})

# Show 5 examples the model got WRONG (if any)
wrong_predictions = results[results['true_label'] != results['predicted']]
if len(wrong_predictions) > 0:
    print(" Examples the model got WRONG (showing 3):")
    print(wrong_predictions[['text', 'true_label', 'confidence']].head(3))
else:
    print(" Perfect score! No mistakes on the test set!")

# Show 5 examples the model got RIGHT
print("\n Examples the model got RIGHT (showing 3 Sensitive & 3 Safe):")
sensitive_correct = results[(results['true_label'] == 1) & (results['predicted'] == 1)]
safe_correct = results[(results['true_label'] == 0) & (results['predicted'] == 0)]

print("\n--- Sensitive texts correctly flagged ---")
print(sensitive_correct[['text', 'confidence']].head(3))

print("\n--- Safe texts correctly allowed ---")
print(safe_correct[['text', 'confidence']].head(3))

# 7. SAVE THE MODEL AND VECTORIZER FOR USE IN YOUR APP
print("\n" + "=" * 60)
print("STEP 7: Saving the model and vectorizer...")
print("=" * 60)

with open('pii_detector_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('tfidf_vectorizer.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

print(" Model saved as 'pii_detector_model.pkl'")
print(" Vectorizer saved as 'tfidf_vectorizer.pkl'")
print("\n ALL DONE! Your model is ready to use.")

"""

# train_model.py (UPDATED VERSION)
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import os


print("=" * 60)
print("STEP 1: Loading the dataset...")
print("=" * 60)

df = pd.read_parquet("pii_detection_dataset.parquet")
print(f"✅ Loaded {len(df):,} total samples.")
print(f"Label distribution:\n{df['label'].value_counts()}")

print("\n" + "=" * 60)
print("STEP 2: Splitting into Train (80%) and Test (20%)...")
print("=" * 60)

X = df['text']
y = df['label']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✅ Training samples: {len(X_train):,}")
print(f"✅ Testing samples:  {len(X_test):,}")

print("\n" + "=" * 60)
print("STEP 3: Converting text to numbers using TF-IDF...")
print("=" * 60)

# 🔥 FIX 1: Use ngrams from 1 to 4 to catch phrases like "social security number"
# 🔥 FIX 2: Increase max_features to 30,000 for more patterns
vectorizer = TfidfVectorizer(
    ngram_range=(1, 4),        # ✅ Changed from (1,2) to (1,4)
    max_features=30000,        # ✅ Changed from 20000 to 30000
    stop_words='english',
    lowercase=True,
    strip_accents='unicode',
    min_df=2,                  # ✅ Ignore words that appear in < 2 documents
    max_df=0.8                 # ✅ Ignore words that appear in > 80% of documents
)

X_train_vectorized = vectorizer.fit_transform(X_train)
X_test_vectorized = vectorizer.transform(X_test)

print(f"✅ Training data shape: {X_train_vectorized.shape}")
print(f"✅ Test data shape:     {X_test_vectorized.shape}")

print("\n" + "=" * 60)
print("STEP 4: Training the Logistic Regression model...")
print("=" * 60)

# 🔥 FIX 3: Use a more powerful solver for large feature sets
model = LogisticRegression(
    C=10.0,                   # ✅ Increased from 1.0 to allow more complex patterns
    max_iter=2000,            # ✅ Increased for convergence
    solver='liblinear',
    random_state=42,
    class_weight='balanced'   # ✅ Handle any class imbalance
)

model.fit(X_train_vectorized, y_train)
print("✅ Model training complete!")

print("\n" + "=" * 60)
print("STEP 5: Evaluating the model on the test set...")
print("=" * 60)

y_pred = model.predict(X_test_vectorized)
y_proba = model.predict_proba(X_test_vectorized)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
print(f"🎯 Overall Accuracy: {accuracy * 100:.2f}%")

print("\n📊 Detailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Safe (0)', 'Sensitive (1)']))

print("\n📋 Confusion Matrix (rows=actual, cols=predicted):")
print(confusion_matrix(y_test, y_pred))

print("\n" + "=" * 60)
print("STEP 6: Saving the model and vectorizer...")
print("=" * 60)

with open('pii_detector_model_v2.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('tfidf_vectorizer_v2.pkl', 'wb') as f:
    pickle.dump(vectorizer, f)

print("✅ Model saved as 'pii_detector_model_v2.pkl'")
print("✅ Vectorizer saved as 'tfidf_vectorizer_v2.pkl'")
print("\n🎉 ALL DONE! Your improved model is ready.")