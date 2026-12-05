# telemetry_logger.py
"""
Telemetry logger for the CAAC framework.
Records every prediction with layer, confidence, latency, and subset classification.
"""
import time
import re
import pandas as pd
from datetime import datetime

class TelemetryLogger:
    def __init__(self, log_path="telemetry_log.csv"):
        self.log_path = log_path
        self.records = []
        
        # Regex patterns used ONLY for subset classification (not detection)
        self.subset_patterns = [
            r'\b\d{3}-\d{2}-\d{4}\b',                     # SSN
            r'\b\d{9}\b',                                  # SSN (no dashes)
            r'\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b',   # Credit Card
            r'\b[\w\.-]+@[\w\.-]+\.\w+\b',                 # Email
            r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',              # Phone
            r'\(\d{3}\)\s?\d{3}-\d{4}',                    # Phone (parens)
            r'\b[A-Z]\d{8}\b',                             # Passport
            r'\b[A-Z]{1,2}\d{6,8}\b',                      # Driver's License
            r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b',     # IP Address
            r'([0-9A-Fa-f]{2}[:-]){5}([0-9A-Fa-f]{2})',    # MAC Address
        ]
    
    def _classify_subset(self, text, true_label):
        """
        Classify a text into 'easy' or 'hard' subset.
        - Easy: true_label == 1 AND a regex pattern matches (surface PII)
        - Hard: true_label == 1 AND NO regex pattern matches (implicit PII)
        - Safe: true_label == 0 (not part of ablation subset analysis)
        """
        if true_label == 0:
            return "safe"
        
        for pattern in self.subset_patterns:
            if re.search(pattern, text):
                return "easy"
        return "hard"
    
    def log(self, text, true_label, result):
        """
        Log a single prediction.
        
        Args:
            text: Input text string
            true_label: Ground truth (0 or 1)
            result: Dict from detector.detect() with keys
                    'is_sensitive', 'confidence', 'layer'
        """
        record = {
            'text': text[:200],  # Truncate for storage
            'true_label': true_label,
            'predicted': 1 if result['is_sensitive'] else 0,
            'confidence': result['confidence'],
            'layer': result['layer'],
            'latency_ms': result.get('latency_ms', None),
            'subset': self._classify_subset(text, true_label),
            'timestamp': datetime.now().isoformat(),
            'correct': int((1 if result['is_sensitive'] else 0) == true_label),
        }
        self.records.append(record)
    
    def save(self):
        """Save all logged records to CSV."""
        df = pd.DataFrame(self.records)
        df.to_csv(self.log_path, index=False)
        print(f" Telemetry saved: {self.log_path} ({len(df)} records)")
        return df
    
    def summary(self):
        """Print a quick summary of the log."""
        df = pd.DataFrame(self.records)
        if df.empty:
            print(" No records logged.")
            return
        
        print("\n" + "="*60)
        print(" TELEMETRY SUMMARY")
        print("="*60)
        print(f"Total samples logged: {len(df)}")
        print(f"\nLayer usage breakdown:")
        for layer, count in df['layer'].value_counts().items():
            print(f"   {layer}: {count} ({count/len(df)*100:.1f}%)")
        
        print(f"\nSubset breakdown:")
        for subset, count in df['subset'].value_counts().items():
            print(f"   {subset}: {count} ({count/len(df)*100:.1f}%)")
        
        print(f"\nOverall accuracy: {df['correct'].mean()*100:.2f}%")
        
        if df['latency_ms'].notna().any():
            print(f"Mean latency: {df['latency_ms'].mean():.2f} ms")
            print(f"Max latency:  {df['latency_ms'].max():.2f} ms")