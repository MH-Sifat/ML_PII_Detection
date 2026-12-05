
# test_my_model.py
import pickle

# Load the trained model
with open('pii_detector_model_v2.pkl', 'rb') as f:
    model = pickle.load(f)

with open('tfidf_vectorizer_v2.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

def check_text(text):
    # Returns warning if text contains sensitive data
    vec = vectorizer.transform([text])
    pred = model.predict(vec)[0]
    confidence = model.predict_proba(vec)[0][1]  # Probability of being sensitive
    
    if pred == 1:
        return f" WARNING: Sensitive data detected! (Confidence: {confidence*100:.1f}%)"
    else:
        return f" Safe to share. (Confidence: {(1-confidence)*100:.1f}%)"

# Test with your own examples
print(" TYPE ANY TEXT TO TEST (Type 'exit' to quit)\n")

while True:
    user_input = input(" Enter text: ")
    if user_input.lower() == 'exit':
        break
    result = check_text(user_input)
    print(result)
    print()




