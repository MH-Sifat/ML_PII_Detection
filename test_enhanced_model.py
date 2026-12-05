
# test_enhanced_model.py
import pickle

# Load the NEW improved model
with open('pii_detector_model_v2.pkl', 'rb') as f:
    model = pickle.load(f)

with open('tfidf_vectorizer_v2.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

def check_text(text):
    vec = vectorizer.transform([text])
    prob = model.predict_proba(vec)[0][1]
    is_sensitive = prob > 0.5
    status = " WARNING" if is_sensitive else " SAFE"
    return status, prob

# Test the SAME texts that failed before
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
]

print(" TESTING ENHANCED MODEL\n")
print("=" * 70)

caught = 0
for text in test_cases:
    status, prob = check_text(text)
    if "WARNING" in status:
        caught += 1
        print(f" CAUGHT (Confidence: {prob*100:.1f}%) → {text}")
    else:
        print(f" STILL MISSED (Confidence: {prob*100:.1f}%) → {text}")

print("\n" + "=" * 70)
print(f" Summary: {caught} out of {len(test_cases)} sensitive texts caught.")