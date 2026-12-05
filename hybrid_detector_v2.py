# hybrid_detector_v2.py  
"""
CAAC (Context-Aware Adaptive Cascade) — Version 2
Replaces fixed keyword list with learned semantic trigger.
"""
import pickle
import re
import time
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from learned_trigger import LearnedTrigger


class PIIDetectorV2:
    def __init__(self, trigger_threshold=0.55):
        #  LAYER 1: REGEX 
        self.regex_patterns = [
            (r'\b\d{3}-\d{2}-\d{4}\b', 'SSN'),
            (r'\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b', 'Credit Card'),
            (r'\b[\w\.-]+@[\w\.-]+\.\w+\b', 'Email'),
            (r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', 'Phone'),
            (r'\b[A-Z]\d{8}\b', 'Passport'),
            (r'\b[A-Z]{1,2}\d{6,8}\b', "Driver's License"),
            (r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b', 'IP Address'),
        ]

        #  LAYER 2: LOGISTIC REGRESSION 
        with open('pii_detector_model_v2.pkl', 'rb') as f:
            self.lr_model = pickle.load(f)
        with open('tfidf_vectorizer_v2.pkl', 'rb') as f:
            self.vectorizer = pickle.load(f)

        #  LAYER 3: BERT 
        self.bert_tokenizer = AutoTokenizer.from_pretrained("./pii_bert_model")
        self.bert_model = AutoModelForSequenceClassification.from_pretrained("./pii_bert_model")
        self.bert_model.eval()

        #  LEARNED TRIGGER (replaces keyword list!) 
        self.trigger = LearnedTrigger(threshold=trigger_threshold)

    def _regex_check(self, text):
        for pattern, label in self.regex_patterns:
            if re.search(pattern, text):
                return True, 1.0, f"Regex ({label})"
        return None

    def _lr_check(self, text):
        vec = self.vectorizer.transform([text])
        prob = self.lr_model.predict_proba(vec)[0][1]
        if prob > 0.95:
            return True, prob, "Logistic Regression (Sensitive)"
        elif prob < 0.05:
            return False, 1 - prob, "Logistic Regression (Safe)"
        else:
            return None

    def _bert_check(self, text):
        inputs = self.bert_tokenizer(text, return_tensors="pt",
                                      truncation=True, max_length=128, padding=True)
        with torch.no_grad():
            outputs = self.bert_model(**inputs)
            prob = torch.softmax(outputs.logits, dim=1)[0][1].item()
        return prob > 0.5, prob

    def detect(self, text):
        """Detect PII with latency measurement and learned trigger."""
        total_start = time.perf_counter()
        
        #  LAYER 1: REGEX 
        r = self._regex_check(text)
        if r:
            is_s, conf, layer = r
            total_latency = (time.perf_counter() - total_start) * 1000
            return {
                'is_sensitive': is_s,
                'confidence': conf,
                'layer': layer,
                'latency_ms': total_latency
            }
        
        #  LEARNED TRIGGER 
        should_trigger, sim, cat = self.trigger.should_trigger(text)
        
        #  LAYER 2: LOGISTIC REGRESSION 
        lr = self._lr_check(text)
        if lr:
            is_s, conf, layer = lr
            
            #  KEY NOVELTY: Trigger overrides confident LR "Safe" decisions
            if should_trigger and not is_s and conf > 0.95:
                bert_s, bert_conf = self._bert_check(text)
                total_latency = (time.perf_counter() - total_start) * 1000
                return {
                    'is_sensitive': bert_s,
                    'confidence': bert_conf,
                    'layer': f'BERT (Triggered by {cat})',
                    'latency_ms': total_latency
                }
            
            total_latency = (time.perf_counter() - total_start) * 1000
            return {
                'is_sensitive': is_s,
                'confidence': conf,
                'layer': layer,
                'latency_ms': total_latency
            }
        
        #  LAYER 3: BERT (Fallback) 
        is_s, conf = self._bert_check(text)
        total_latency = (time.perf_counter() - total_start) * 1000
        return {
            'is_sensitive': is_s,
            'confidence': conf,
            'layer': 'BERT (Deep Learning)',
            'latency_ms': total_latency
        }