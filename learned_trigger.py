# learned_trigger.py
"""
Stage 3b: Learned implicit-PII trigger detector.
Replaces the fixed keyword list with semantic similarity.
"""
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

class LearnedTrigger:
    def __init__(self, exemplar_path="exemplar_bank.json", 
                 model_name="all-MiniLM-L6-v2", threshold=0.55):
        """
        Args:
            exemplar_path: Path to exemplar bank JSON
            model_name: Sentence transformer model (small, fast)
            threshold: Cosine similarity threshold for triggering BERT
        """
        # Load exemplar bank
        with open(exemplar_path) as f:
            self.exemplars = json.load(f)
        
        # Load encoder
        print("📥 Loading sentence encoder (MiniLM)...")
        self.encoder = SentenceTransformer(model_name)
        
        # Pre-compute exemplar embeddings
        exemplar_texts = [e['text'] for e in self.exemplars]
        print(f"🔢 Encoding {len(exemplar_texts)} exemplars...")
        self.exemplar_embeddings = self.encoder.encode(
            exemplar_texts, 
            convert_to_numpy=True,
            show_progress_bar=False
        )
        
        self.threshold = threshold
        print(f"✅ Trigger initialized (threshold={threshold})")
    
    def should_trigger(self, text):
        """
        Returns (should_trigger: bool, max_similarity: float, matched_category: str)
        """
        # Encode input
        text_emb = self.encoder.encode([text], convert_to_numpy=True)
        
        # Compute cosine similarity with all exemplars
        sims = cosine_similarity(text_emb, self.exemplar_embeddings)[0]
        
        max_idx = int(np.argmax(sims))
        max_sim = float(sims[max_idx])
        
        should_trigger = max_sim >= self.threshold
        matched_category = self.exemplars[max_idx]['category'] if should_trigger else None
        
        return should_trigger, max_sim, matched_category


# ---------- QUICK TEST ----------
if __name__ == "__main__":
    trigger = LearnedTrigger()
    
    # Test on sentences that LR MISSED
    test_cases = [
        "I turn sixty in two years",            # Should trigger
        "I carry an EpiPen everywhere I go",    # Should trigger
        "I can see the Eiffel Tower from my bedroom",  # Should trigger
        "I like pizza",                         # Should NOT trigger
        "The weather is nice today",            # Should NOT trigger
        "What time is the meeting",             # Should NOT trigger
    ]
    
    print("\n" + "="*70)
    print("TRIGGER DETECTOR TEST")
    print("="*70)
    for text in test_cases:
        should, sim, cat = trigger.should_trigger(text)
        status = "🔔 TRIGGER" if should else "⏭️  SKIP"
        print(f"{status} | sim={sim:.3f} | cat={cat}")
        print(f"       Text: {text}\n")