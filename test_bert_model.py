# test_bert_model.py
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

# Load the trained BERT model
model_path = "./pii_bert_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForSequenceClassification.from_pretrained(model_path)
model.eval()

def check_text(text):
    # Tokenize
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=128, padding=True)
    
    # Predict
    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)
        prob_sensitive = probabilities[0][1].item()  # Probability of being sensitive
    
    is_sensitive = prob_sensitive > 0.5
    status = " WARNING" if is_sensitive else " SAFE"
    return status, prob_sensitive

# Test the same texts that failed before
test_cases = [
    "My social security is 987-65-4321",
    "Credit card: 4532 1234 5678 9012",
    "SSN: 987654321",
    "cc # 4111-1111-1111-1111",
    "phone: 212.555.7890",
    "My SSN: 987 65 4321",
    "I was born on March 15, 1985",
    "My mother's maiden name is Smith",
    "My first pet's name was Max",
    "My annual salary is $85,000",
    "I like pizza",  # Should be safe
    "The weather is nice today",  # Should be safe
]

print(" TESTING BERT MODEL\n")
print("=" * 70)

caught = 0
for text in test_cases:
    status, prob = check_text(text)
    if "WARNING" in status:
        caught += 1
        print(f" CAUGHT (Confidence: {prob*100:.1f}%) → {text}")
    else:
        print(f" MISSED (Confidence: {prob*100:.1f}%) → {text}")

print("\n" + "=" * 70)
print(f" Summary: {caught} out of {len(test_cases)} sensitive texts caught.")