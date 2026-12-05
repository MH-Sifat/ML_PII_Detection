

# hybrid_detector.py (FULLY UPDATED WITH EXPANDED TESTS)
import pickle
import re
import torch
import time
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class PIIDetectorFramework:
    def __init__(self):
        #  LAYER 1: REGEX 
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
        
        #  LAYER 2: LOGISTIC REGRESSION 
        try:
            with open('pii_detector_model_v2.pkl', 'rb') as f:
                self.lr_model = pickle.load(f)
            with open('tfidf_vectorizer_v2.pkl', 'rb') as f:
                self.vectorizer = pickle.load(f)
            self.lr_available = True
            print(" Logistic Regression loaded.")
        except Exception as e:
            self.lr_available = False
            print(f" Logistic Regression not found: {e}")
        
        #  LAYER 3: BERT 
        try:
            self.bert_tokenizer = AutoTokenizer.from_pretrained("./pii_bert_model")
            self.bert_model = AutoModelForSequenceClassification.from_pretrained("./pii_bert_model")
            self.bert_model.eval()
            self.bert_available = True
            print(" BERT loaded.")
        except Exception as e:
            self.bert_available = False
            print(f" BERT not found: {e}")
    
    def _regex_check(self, text):
        for pattern, label in self.regex_patterns:
            if re.search(pattern, text):
                return True, 1.0, f"Regex ({label})"
        return None
    
    def _lr_check(self, text):
        """Layer 2: Logistic Regression - Trust when confident (>95%)"""
        if not self.lr_available:
            return None
        
        #  FORCE BERT for contextual PII cases (LR is confidently WRONG)
        hard_contextual = ['maiden', 'pet', 'salary', 'born', 'diagnosed', 'blood', 'medical', 'insurance', 'otp', 'token', 'api key']
        if any(word in text.lower() for word in hard_contextual):
            return None  # Skip LR, BERT will handle
        
        vec = self.vectorizer.transform([text])
        prob = self.lr_model.predict_proba(vec)[0][1]
        
        # Trust LR if > 95% confident
        if prob > 0.95:
            return True, prob, "Logistic Regression (Sensitive)"
        elif prob < 0.05:
            return False, 1 - prob, "Logistic Regression (Safe)"
        else:
            return None  # Unsure, pass to BERT
    
    def _bert_check(self, text):
        if not self.bert_available:
            return False, 0.5
        inputs = self.bert_tokenizer(text, return_tensors="pt", truncation=True, max_length=128, padding=True)
        with torch.no_grad():
            outputs = self.bert_model(**inputs)
            prob = torch.softmax(outputs.logits, dim=1)[0][1].item()
        return prob > 0.5, prob

    def detect(self, text):
     """
     Detect PII with latency measurement.
     Returns: {'is_sensitive', 'confidence', 'layer', 'latency_ms'}
     """
     total_start = time.perf_counter()
    
     #  LAYER 1: REGEX 
     layer_start = time.perf_counter()
     regex_result = self._regex_check(text)
     regex_latency = (time.perf_counter() - layer_start) * 1000  # ms
     
     if regex_result is not None:
         is_sensitive, confidence, layer = regex_result
         total_latency = (time.perf_counter() - total_start) * 1000
         return {
             'is_sensitive': is_sensitive,
             'confidence': confidence,
             'layer': layer,
             'latency_ms': total_latency
         }
     
     #  LAYER 2: LOGISTIC REGRESSION 
     layer_start = time.perf_counter()
     lr_result = self._lr_check(text)
     lr_latency = (time.perf_counter() - layer_start) * 1000
     
     if lr_result is not None:
         is_sensitive, confidence, layer = lr_result
         total_latency = (time.perf_counter() - total_start) * 1000
         return {
             'is_sensitive': is_sensitive,
             'confidence': confidence,
             'layer': layer,
             'latency_ms': total_latency
         }
     
     #  LAYER 3: BERT 
     layer_start = time.perf_counter()
     bert_result = self._bert_check(text)
     bert_latency = (time.perf_counter() - layer_start) * 1000
     is_sensitive, confidence = bert_result
     
     total_latency = (time.perf_counter() - total_start) * 1000
     return {
         'is_sensitive': is_sensitive,
         'confidence': confidence,
         'layer': 'BERT (Deep Learning)',
         'latency_ms': total_latency
     }


#  TEST WITH EXPANDED SUITE 
if __name__ == "__main__":
    print("🔍 Initializing Hybrid Detection Framework...")
    detector = PIIDetectorFramework()
    
    test_texts = [

        # EXACT PATTERNS (Should use REGEX)

        "My social security is 987-65-4321",
        "Credit card: 4532 1234 5678 9012",
        "SSN: 987654321",
        "phone: 212.555.7890",
        "Email: john.doe@company.com",
        "My SSN is 123-45-6789",
        "Call me at (555) 123-4567",
        "Passport: E12345678",
        "Driver's license: S987654321",
        "Bank account: 1234567890",
        "Routing number: 021000021",
        "IP address: 192.168.1.1",
        "MAC address: 00:14:22:01:23:45",
        

        # OBVIOUS SAFE TEXTS (Should use LOGISTIC REGRESSION)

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
        

        # CONTEXTUAL PII (Should use BERT - DEEP LEARNING)

        "I was born on March 15, 1985",
        "My mother's maiden name is Smith",
        "My annual salary is $85,000",
        "My first pet's name was Max",
        "Please send the verification code to 555-0199",
        "My date of birth is 12/25/1990",
        "My blood type is O-negative",
        "I was diagnosed with diabetes in 2018",
        "I take 50mg of Lisinopril daily",
        "My medical record number is MR-987654",
        "My passport number is E12345678",
        "My driver's license is S987654321",
        "My bank account number is 123456789",
        "My credit score is 720",
        "My social security number is 987-65-4321",
        "My Tax ID is 12-3456789",
        "My employee ID is EMP-98765",
        "My student ID is S-123456",
        "My insurance policy number is POL-987654",
        "My VIN number is 1HGCM82633A123456",
        

        # AMBIGUOUS / EDGE CASES (Should use BERT - DEEP LEARNING)

        "The patient's blood pressure was 120/80",
        "My mother was born in 1960",
        "The company's revenue was $1.5 million",
        "My salary is confidential",
        "Please don't share my personal information",
        "This is private and confidential",
        "For your eyes only",
        "Do not forward this email",
        "My private key is stored securely",
        "The API key is sk-proj-abc123def456",
        "My secret token is ghp_abcdefghijklmnopqrstuvwxyz",
        "The OTP for my account is 482936",
        "My PIN number is 1234",
        "My mother's birthday is July 4th",
        "My father's middle name is James",
        "My childhood nickname was Sunny",
        

        # MIXED / COMPLEX TEXTS (Should use BERT - DEEP LEARNING)

        "Hi John, my SSN is 987-65-4321, please keep it safe",
        "Dear support, my account number is 123456789 and I need help",
        "My name is Jane and I was born in January 1990",
        "Please find attached my passport copy: E12345678",
        "Here is my credit card: 4532-1234-5678-9012 for the payment",
        "My email is jane.doe@gmail.com and phone is 555-123-4567",
        

        # SAFE TEXTS WITH NUMBERS (Should use LOGISTIC REGRESSION)

        "I have 3 cats and 2 dogs",
        "There are 5 people in my family",
        "The meeting is at 3 PM",
        "I need 10 minutes",
        "The total cost is $25.50",
        "I have 2 brothers and 1 sister",
        "The temperature is 72 degrees",
        "My room number is 405",
        "The bus arrives at 8:30 AM",
    ]
    
    print("\n" + "="*90)
    print(f"{'RESULT':<12} | {'LAYER':<35} | {'CONFIDENCE':<12} | TEXT")
    print("-"*90)
    
    sensitive_count = 0
    safe_count = 0
    layer_stats = {'Regex': 0, 'Logistic Regression': 0, 'BERT': 0}
    
    for text in test_texts:
        result = detector.detect(text)
        status = " SENSITIVE" if result['is_sensitive'] else " SAFE"
        
        if result['is_sensitive']:
            sensitive_count += 1
        else:
            safe_count += 1
        
        # Track layer usage
        if 'Regex' in result['layer']:
            layer_stats['Regex'] += 1
        elif 'Logistic' in result['layer']:
            layer_stats['Logistic Regression'] += 1
        else:
            layer_stats['BERT'] += 1
        
        print(f"{status:<12} | {result['layer']:<35} | {result['confidence']*100:>6.1f}%   | {text[:50]}...")
    
    print("\n" + "="*90)
    print(" SUMMARY STATISTICS")
    print("-"*90)
    print(f"Total texts tested: {len(test_texts)}")
    print(f" Sensitive detected: {sensitive_count}")
    print(f" Safe detected: {safe_count}")
    print(f"\nLayer Usage:")
    for layer, count in layer_stats.items():
        print(f"   {layer}: {count} texts ({count/len(test_texts)*100:.1f}%)")
    