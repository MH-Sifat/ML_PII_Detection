# model_evaluation.py
import pickle
import re
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score

class PIIDetectorFramework:
    def __init__(self):
        # -------- LAYER 1: REGEX --------
        self.regex_patterns = [
            (r'\b\d{3}-\d{2}-\d{4}\b', 'SSN'),
            (r'\b\d{9}\b', 'SSN'),
            (r'\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b', 'Credit Card'),
            (r'\b\d{4}[- ]?\d{6}[- ]?\d{5}\b', 'Credit Card (Amex)'),
            (r'\b[\w\.-]+@[\w\.-]+\.\w+\b', 'Email'),
            (r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', 'Phone'),
            (r'\b\d{3} \d{3} \d{4}\b', 'Phone'),
            (r'\(\d{3}\)\s?\d{3}-\d{4}', 'Phone'),
            (r'\b[A-Z]\d{8}\b', 'Passport'),
            (r'\b[A-Z]{1,2}\d{6,8}\b', "Driver's License"),
            (r'\b\d{9}\b', 'Routing Number'),
            (r'\b\d{10,12}\b', 'Bank Account'),
            (r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b', 'IP Address'),
            (r'([0-9A-Fa-f]{2}[:-]){5}([0-9A-Fa-f]{2})', 'MAC Address'),
            (r'\b\d{3}-\d{2}-\d{4}\b', 'Tax ID'),
        ]
        
        # -------- LAYER 2: LOGISTIC REGRESSION --------
        try:
            with open('pii_detector_model_v2.pkl', 'rb') as f:
                self.lr_model = pickle.load(f)
            with open('tfidf_vectorizer_v2.pkl', 'rb') as f:
                self.vectorizer = pickle.load(f)
            self.lr_available = True
        except:
            self.lr_available = False
        
        # -------- LAYER 3: BERT --------
        try:
            self.bert_tokenizer = AutoTokenizer.from_pretrained("./pii_bert_model")
            self.bert_model = AutoModelForSequenceClassification.from_pretrained("./pii_bert_model")
            self.bert_model.eval()
            self.bert_available = True
        except:
            self.bert_available = False
    
    def _regex_check(self, text):
        for pattern, label in self.regex_patterns:
            if re.search(pattern, text):
                return True, 1.0, f"Regex ({label})"
        return None
    
    def _lr_check(self, text):
        if not self.lr_available:
            return None
        hard_contextual = ['maiden', 'pet', 'salary', 'born', 'diagnosed', 'blood', 'medical', 'insurance', 'otp', 'token', 'api key']
        if any(word in text.lower() for word in hard_contextual):
            return None
        vec = self.vectorizer.transform([text])
        prob = self.lr_model.predict_proba(vec)[0][1]
        if prob > 0.95:
            return True, prob, "Logistic Regression (Sensitive)"
        elif prob < 0.05:
            return False, 1 - prob, "Logistic Regression (Safe)"
        else:
            return None
    
    def _bert_check(self, text):
        if not self.bert_available:
            return False, 0.5
        inputs = self.bert_tokenizer(text, return_tensors="pt", truncation=True, max_length=128, padding=True)
        with torch.no_grad():
            outputs = self.bert_model(**inputs)
            prob = torch.softmax(outputs.logits, dim=1)[0][1].item()
        return prob > 0.5, prob
    
    def detect(self, text):
        regex_result = self._regex_check(text)
        if regex_result is not None:
            is_sensitive, confidence, layer = regex_result
            return {'is_sensitive': is_sensitive, 'confidence': confidence, 'layer': layer}
        
        lr_result = self._lr_check(text)
        if lr_result is not None:
            is_sensitive, confidence, layer = lr_result
            return {'is_sensitive': is_sensitive, 'confidence': confidence, 'layer': layer}
        
        bert_result = self._bert_check(text)
        is_sensitive, confidence = bert_result
        return {'is_sensitive': is_sensitive, 'confidence': confidence, 'layer': 'BERT (Deep Learning)'}


# ============================================
# TEST DATASET: 100 PII + 100 NON-PII TEXTS
# ============================================

pii_texts = [
    # --- Exact PII (Regex) ---
    "My social security is 987-65-4321",
    "SSN: 123-45-6789",
    "Credit card: 4532 1234 5678 9012",
    "Credit card: 4111-1111-1111-1111",
    "Email: john.doe@gmail.com",
    "My email is jane.smith@company.com",
    "Phone: 555-123-4567",
    "Call me at (212) 555-7890",
    "Passport: E12345678",
    "Driver's license: S987654321",
    "Bank account: 1234567890",
    "Routing number: 021000021",
    "IP address: 192.168.1.1",
    "MAC address: 00:14:22:01:23:45",
    "Tax ID: 12-3456789",
    
    # --- Contextual PII (BERT) ---
    "I was born on March 15, 1985",
    "My date of birth is 12/25/1990",
    "My mother's maiden name is Smith",
    "My first pet's name was Max",
    "My annual salary is $85,000",
    "My blood type is O-negative",
    "I was diagnosed with diabetes in 2018",
    "I take 50mg of Lisinopril daily",
    "My medical record number is MR-987654",
    "My insurance policy number is POL-987654",
    "My VIN number is 1HGCM82633A123456",
    "My credit score is 720",
    "My employee ID is EMP-98765",
    "My student ID is S-123456",
    "My social security number is 987-65-4321",
    "My Tax ID is 12-3456789",
    "My passport number is E12345678",
    "My driver's license is S987654321",
    "My bank account number is 123456789",
    
    # --- Obfuscated PII ---
    "ssn: 987 65 4321",
    "cc # 4532-1234-5678-9012",
    "phone: 212.555.7890",
    "email: john.doe@yahoo.com",
    "passport: E12345678",
    
    # --- Security Credentials ---
    "My password is MySecurePass123!",
    "API key: sk-proj-abc123def456",
    "My secret token is ghp_abcdefghijklmnopqrstuvwxyz",
    "The OTP for my account is 482936",
    "My PIN number is 1234",
    "My private key is stored securely",
    "The API key is sk-proj-abc123def456",
    "My secret token is ghp_abcdefghijklmnopqrstuvwxyz",
    
    # --- Sensitive Questions ---
    "What is my mother's maiden name?",
    "What was your first pet's name?",
    "What is your date of birth?",
    "What is your social security number?",
    "Please provide your credit card details",
    "Send me your bank account number",
    "I need your passport information",
    "Please verify your identity with your SSN",
    "Your medical records are confidential",
    
    # --- Mixed PII ---
    "Hi, my name is John Smith, my SSN is 987-65-4321",
    "Dear support, my account number is 123456789 and I need help",
    "My name is Jane and I was born in January 1990",
    "Please find attached my passport copy: E12345678",
    "Here is my credit card: 4532-1234-5678-9012 for the payment",
    "My email is jane.doe@gmail.com and phone is 555-123-4567",
    "I was born on March 15, 1985 and my SSN is 987-65-4321",
    "My mother's maiden name is Smith, and my salary is $85,000",
    "Please send the OTP to 555-0199",
    "My blood type is O-negative and I was diagnosed in 2018",
    
    # --- More Contextual PII ---
    "My mother was born in 1960",
    "My salary is confidential",
    "Please don't share my personal information",
    "This is private and confidential",
    "For your eyes only",
    "Do not forward this email",
    "My childhood nickname was Sunny",
    "My father's middle name is James",
    "My mother's birthday is July 4th",
    "The patient's blood pressure was 120/80",
]

non_pii_texts = [
    # --- Safe Conversations ---
    "I like pizza",
    "The weather is nice today",
    "What time is the meeting?",
    "I enjoy reading books",
    "Can you pass me the salt?",
    "The movie was fantastic!",
    "I'm going to the grocery store",
    "Let's meet at 5 PM",
    "Have you seen the new episode?",
    "The traffic was terrible this morning",
    "I love listening to music",
    "What's your favorite color?",
    "The restaurant was amazing",
    "I need to buy groceries",
    "It's raining outside",
    "I had a great day today",
    "Let's go to the park",
    "The coffee is delicious",
    "I'm feeling tired",
    "The weekend is coming soon",
    
    # --- Safe Numbers (No PII) ---
    "I have 3 cats and 2 dogs",
    "There are 5 people in my family",
    "The meeting is at 3 PM",
    "I need 10 minutes",
    "The total cost is $25.50",
    "I have 2 brothers and 1 sister",
    "The temperature is 72 degrees",
    "My room number is 405",
    "The bus arrives at 8:30 AM",
    "I have 1000 followers on Instagram",
    "The store is located at 123 Main Street",
    "The recipe calls for 2 cups of flour",
    
    # --- General Topics ---
    "The company was founded in 1990",
    "The population of the city is 1.5 million",
    "The product costs $99.99",
    "The event is scheduled for next week",
    "I bought a new laptop yesterday",
    "The book has 300 pages",
    "The movie was released in 2015",
    "The building is 50 years old",
    "The average temperature is 65°F",
    "The car has 50,000 miles on it",
    "The meeting room is Room 202",
    
    # --- Safe Questions ---
    "How are you doing today?",
    "What are you planning for the weekend?",
    "Where is the nearest coffee shop?",
    "When is the next train?",
    "How much does this cost?",
    "What time does the store close?",
    "How long does it take to get there?",
    "What is the best restaurant in town?",
    "Can you recommend a good movie?",
    "What's your favorite book?",
    
    # --- Safe Business Phrases ---
    "Please review the attached document",
    "I'll send you the report by tomorrow",
    "We need to schedule a meeting",
    "The project is on track",
    "Let's discuss this in more detail",
    "I'll forward you the email",
    "Please update the spreadsheet",
    "The deadline is next Friday",
    "Here is the agenda for the meeting",
    "We received your feedback",
    
    # --- More Safe Texts ---
    "The sun is shining brightly",
    "I'm going for a walk",
    "The food at that restaurant is excellent",
    "I'm learning Python programming",
    "The gym opens at 6 AM",
    "I'll call you later",
    "The flowers are blooming",
    "It's a beautiful day",
    "I'm watching Netflix tonight",
    "The kids are playing in the yard",
    "I'm making dinner right now",
    "The traffic light is green",
    "I love traveling to new places",
    "The music is too loud",
    "I'm reading a fascinating book",
]

# Combine and create balanced dataset
all_texts = pii_texts + non_pii_texts
true_labels = [1] * len(pii_texts) + [0] * len(non_pii_texts)

# Print counts
print(f"✅ Total PII texts: {len(pii_texts)}")
print(f"✅ Total Non-PII texts: {len(non_pii_texts)}")
print(f"✅ Total test samples: {len(all_texts)}")

# ============================================
# RUN EVALUATION
# ============================================

print("\n🔍 Running evaluation on hybrid detector...")
detector = PIIDetectorFramework()

predictions = []
confidences = []
layers_used = []

for text in all_texts:
    result = detector.detect(text)
    predictions.append(1 if result['is_sensitive'] else 0)
    confidences.append(result['confidence'])
    layers_used.append(result['layer'])

# ============================================
# CALCULATE METRICS
# ============================================

accuracy = accuracy_score(true_labels, predictions)
precision = precision_score(true_labels, predictions)
recall = recall_score(true_labels, predictions)
f1 = f1_score(true_labels, predictions)
cm = confusion_matrix(true_labels, predictions)

print("\n" + "="*70)
print("📊 EVALUATION RESULTS")
print("="*70)
print(f"Accuracy:  {accuracy*100:.2f}%")
print(f"Precision: {precision*100:.2f}%")
print(f"Recall:    {recall*100:.2f}%")
print(f"F1 Score:  {f1*100:.2f}%")

print("\n📋 Detailed Classification Report:")
print(classification_report(true_labels, predictions, target_names=['Safe (0)', 'Sensitive (1)']))

print(f"\nConfusion Matrix:")
print(f"              Predicted")
print(f"              Safe   Sensitive")
print(f"Actual Safe   {cm[0][0]:>5}   {cm[0][1]:>5}")
print(f"       Sensitive {cm[1][0]:>5}   {cm[1][1]:>5}")

# ============================================
# LAYER USAGE STATISTICS
# ============================================

print("\n📊 Layer Usage Statistics:")
layer_counts = {}
for layer in layers_used:
    layer_counts[layer] = layer_counts.get(layer, 0) + 1

for layer, count in layer_counts.items():
    print(f"   {layer}: {count} texts ({count/len(all_texts)*100:.1f}%)")

# ============================================
# FIND MISCLASSIFICATIONS
# ============================================

misclassified = []
for i, (true, pred, text, conf) in enumerate(zip(true_labels, predictions, all_texts, confidences)):
    if true != pred:
        misclassified.append({
            'text': text,
            'true': 'PII' if true == 1 else 'Safe',
            'predicted': 'PII' if pred == 1 else 'Safe',
            'confidence': conf
        })

print(f"\n❌ Misclassified Texts ({len(misclassified)} out of {len(all_texts)}):")
for i, item in enumerate(misclassified[:10]):
    print(f"   {i+1}. True: {item['true']} | Pred: {item['predicted']} | Conf: {item['confidence']*100:.1f}%")
    print(f"      Text: {item['text'][:60]}...")

# ============================================
# GENERATE GRAPHS
# ============================================

fig, axes = plt.subplots(2, 2, figsize=(14, 12))
fig.suptitle('PII Detection Model Performance Evaluation', fontsize=16, fontweight='bold')

# 1. Confusion Matrix Heatmap
ax1 = axes[0, 0]
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Safe (0)', 'Sensitive (1)'],
            yticklabels=['Safe (0)', 'Sensitive (1)'],
            ax=ax1)
ax1.set_title('Confusion Matrix', fontsize=14)
ax1.set_xlabel('Predicted', fontsize=12)
ax1.set_ylabel('Actual', fontsize=12)

# 2. Metrics Bar Chart
ax2 = axes[0, 1]
metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
values = [accuracy, precision, recall, f1]
colors = ['#2ecc71', '#3498db', '#e74c3c', '#f39c12']
bars = ax2.bar(metrics, values, color=colors, edgecolor='black', linewidth=1)
ax2.set_ylim(0, 1)
ax2.set_title('Performance Metrics', fontsize=14)
ax2.set_ylabel('Score', fontsize=12)
for bar, val in zip(bars, values):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
             f'{val*100:.1f}%', ha='center', va='bottom', fontsize=11, fontweight='bold')

# 3. Layer Usage Pie Chart
ax3 = axes[1, 0]
layer_names = list(layer_counts.keys())
layer_values = list(layer_counts.values())
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
ax3.pie(layer_values, labels=layer_names, autopct='%1.1f%%', startangle=90, colors=colors)
ax3.set_title('Layer Usage Distribution', fontsize=14)

# 4. Confidence Score Distribution
ax4 = axes[1, 1]
correct = [conf for i, conf in enumerate(confidences) if true_labels[i] == predictions[i]]
incorrect = [conf for i, conf in enumerate(confidences) if true_labels[i] != predictions[i]]
ax4.hist(correct, bins=20, alpha=0.7, label='Correct Predictions', color='#2ecc71', edgecolor='black')
ax4.hist(incorrect, bins=20, alpha=0.7, label='Incorrect Predictions', color='#e74c3c', edgecolor='black')
ax4.set_xlabel('Confidence Score', fontsize=12)
ax4.set_ylabel('Frequency', fontsize=12)
ax4.set_title('Confidence Score Distribution', fontsize=14)
ax4.legend()

plt.tight_layout()
plt.savefig('model_performance.png', dpi=300, bbox_inches='tight')
print(f"\n✅ Graph saved as 'model_performance.png'")
plt.show()

# ============================================
# SAVE DETAILED RESULTS TO CSV
# ============================================

results_df = pd.DataFrame({
    'text': all_texts,
    'true_label': true_labels,
    'predicted': predictions,
    'confidence': confidences,
    'layer': layers_used,
    'correct': [1 if t == p else 0 for t, p in zip(true_labels, predictions)]
})
results_df.to_csv('evaluation_results.csv', index=False)
print(f"✅ Detailed results saved as 'evaluation_results.csv'")

print("\n🎉 Evaluation complete!")