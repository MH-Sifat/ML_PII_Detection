# hybrid_detector_v3.py
"""
CAAC v3 — Context-Aware Adaptive Cascade
- Learned semantic trigger (replaces fixed keyword list)
- Retrained BERT v3 for implicit-PII handling
- Calibrated adaptive thresholds (Platt scaling + sweep)
"""
import pickle
import re
import time
import json
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from learned_trigger import LearnedTrigger
from calibration_wrapper import CalibratedLRWrapper

class PIIDetectorV3:
    def __init__(self, trigger_threshold=0.55):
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
            (r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b', 'IP Address'),
            (r'([0-9A-Fa-f]{2}[:-]){5}([0-9A-Fa-f]{2})', 'MAC Address'),
        ]

        #  LAYER 2: CALIBRATED LOGISTIC REGRESSION 
        try:
            with open('pii_detector_model_v2_calibrated.pkl', 'rb') as f:
                self.lr_model = pickle.load(f)
            with open('tfidf_vectorizer_v2.pkl', 'rb') as f:
                self.vectorizer = pickle.load(f)
            self.lr_available = True
            print(" Calibrated Logistic Regression loaded.")
        except Exception as e:
            self.lr_available = False
            print(f" Calibrated LR not found: {e}")
            print("   Falling back to uncalibrated LR...")
            try:
                with open('pii_detector_model_v2.pkl', 'rb') as f:
                    self.lr_model = pickle.load(f)
                with open('tfidf_vectorizer_v2.pkl', 'rb') as f:
                    self.vectorizer = pickle.load(f)
                self.lr_available = True
            except Exception as e2:
                print(f" LR not available at all: {e2}")

        #  CALIBRATED THRESHOLDS 
        try:
            with open('optimal_thresholds.json') as f:
                thresholds = json.load(f)
            self.lower_threshold = thresholds['lower']
            self.upper_threshold = thresholds['upper']
            print(f" Calibrated thresholds loaded: lower={self.lower_threshold}, upper={self.upper_threshold}")
        except Exception as e:
            # Fallback to standard thresholds
            self.lower_threshold = 0.05
            self.upper_threshold = 0.95
            print(f"  optimal_thresholds.json not found, using defaults: lower=0.05, upper=0.95")

        #  LAYER 3: BERT v3 (RETRAINED) 
        try:
            print("📥 Loading retrained BERT v3...")
            self.bert_tokenizer = AutoTokenizer.from_pretrained("./pii_bert_model_v3")
            self.bert_model = AutoModelForSequenceClassification.from_pretrained("./pii_bert_model_v3")
            self.bert_model.eval()
            self.bert_available = True
            print(" BERT v3 loaded.")
        except Exception as e:
            self.bert_available = False
            print(f" BERT v3 not found: {e}")

        #  LEARNED TRIGGER 
        try:
            self.trigger = LearnedTrigger(threshold=trigger_threshold)
        except Exception as e:
            self.trigger = None
            print(f"  Trigger not available: {e}")


    # LAYER 1: REGEX

    def _regex_check(self, text):
        for pattern, label in self.regex_patterns:
            if re.search(pattern, text):
                return True, 1.0, f"Regex ({label})"
        return None


    # LAYER 2: CALIBRATED LOGISTIC REGRESSION

    def _lr_check(self, text):
        """Uses calibrated thresholds loaded from optimal_thresholds.json."""
        if not self.lr_available:
            return None

        vec = self.vectorizer.transform([text])
        prob = self.lr_model.predict_proba(vec)[0][1]

        # Use calibrated adaptive thresholds
        if prob > self.upper_threshold:
            return True, prob, "Logistic Regression (Sensitive)"
        elif prob < self.lower_threshold:
            return False, 1 - prob, "Logistic Regression (Safe)"
        else:
            return None  # Uncertain — escalate to BERT


    # LAYER 3: BERT

    def _bert_check(self, text):
        if not self.bert_available:
            return False, 0.5
        inputs = self.bert_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding=True
        )
        with torch.no_grad():
            outputs = self.bert_model(**inputs)
            prob = torch.softmax(outputs.logits, dim=1)[0][1].item()
        return prob > 0.5, max(prob, 1-prob)


    # MASTER DETECT

    def detect(self, text):
        """Detect PII with latency measurement and learned trigger."""
        total_start = time.perf_counter()

        #  LAYER 1: REGEX 
        r = self._regex_check(text)
        if r:
            is_s, conf, layer = r
            return {
                'is_sensitive': is_s,
                'confidence': conf,
                'layer': layer,
                'latency_ms': (time.perf_counter() - total_start) * 1000
            }

        #  LEARNED TRIGGER 
        if self.trigger is not None:
            should_trigger, sim, cat = self.trigger.should_trigger(text)
        else:
            should_trigger, sim, cat = False, 0.0, None

        #  LAYER 2: CALIBRATED LR 
        lr = self._lr_check(text)
        if lr:
            is_s, conf, layer = lr

            #  KEY NOVELTY: Trigger overrides confident LR "Safe" decisions
            if should_trigger and not is_s and conf > self.upper_threshold:
                bert_s, bert_conf = self._bert_check(text)
                return {
                    'is_sensitive': bert_s,
                    'confidence': bert_conf,
                    'layer': f'BERT v3 (Triggered by {cat})',
                    'latency_ms': (time.perf_counter() - total_start) * 1000
                }

            return {
                'is_sensitive': is_s,
                'confidence': conf,
                'layer': layer,
                'latency_ms': (time.perf_counter() - total_start) * 1000
            }

        #  LAYER 3: BERT (Fallback) 
        is_s, conf = self._bert_check(text)
        return {
            'is_sensitive': is_s,
            'confidence': conf,
            'layer': 'BERT v3 (Deep Learning)',
            'latency_ms': (time.perf_counter() - total_start) * 1000
        }



# QUICK SANITY TEST

if __name__ == "__main__":
    print("="*70)
    print("CAAC v3 SANITY TEST")
    print("="*70)

    detector = PIIDetectorV3()

    test_texts = [
        # Regex
        "My SSN is 123-45-6789",
        "Credit card: 4532 1234 5678 9012",
        # Obvious safe (LR)
        "I like pizza",
        "The weather is nice today",
        # Implicit PII (triggered)
        "I turn sixty in two years",
        "My mother's maiden name is Smith",
        "I carry an EpiPen everywhere I go",
        # Ambiguous
        "I was born on March 15, 1985",
    ]

    print("\n" + "="*90)
    print(f"{'RESULT':<12} | {'LAYER':<40} | {'CONF':<8} | TEXT")
    print("-"*90)

    for text in test_texts:
        result = detector.detect(text)
        status = " SENSITIVE" if result['is_sensitive'] else " SAFE"
        print(f"{status:<12} | {result['layer']:<40} | {result['confidence']*100:>5.1f}%  | {text}")