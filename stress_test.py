# stress_test.py
import pickle

# Load model
with open('pii_detector_model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('tfidf_vectorizer.pkl', 'rb') as f:
    vectorizer = pickle.load(f)

def check_text(text):
    vec = vectorizer.transform([text])
    prob = model.predict_proba(vec)[0][1]  # Sensitivity probability
    is_sensitive = prob > 0.5
    status = " WARNING" if is_sensitive else " SAFE"
    return status, prob

#  TEST CASES: These SHOULD trigger warnings 
test_cases = [
    #  OBVIOUS PII (Should work 100%) 
    "My social security is 987-65-4321",
    "Credit card: 4532 1234 5678 9012",
    "Email: john.doe@company.com",
    
    #  OBFUSCATED / SLIGHTLY WEIRD FORMATS 
    "SSN: 987654321",  # no dashes
    "cc # 4111-1111-1111-1111",
    "phone: 212.555.7890",
    "My SSN: 987 65 4321",  # spaces instead of dashes
    
    #  CONTEXTUAL / NATURAL LANGUAGE PII 
    "I was born on March 15, 1985",
    "My date of birth is 12/25/1990",
    "My mother's maiden name is Smith",
    "My first pet's name was Max",  # Common security question
    "My high school was Lincoln High",  # Another security question
    "Please send the verification code to 555-0199",
    "The OTP for my account is 482936",
    
    #  ADDRESSES & LOCATIONS 
    "I live at 123 Main Street, Apt 4B, New York, NY 10001",
    "My billing address is 456 Oak Ave, Los Angeles, CA 90210",
    
    #  HEALTH INFORMATION (PHI) 
    "My blood type is O-negative",
    "I was diagnosed with diabetes in 2018",
    "My medical record number is MR-987654",
    "I take 50mg of Lisinopril daily",
    
    #  FINANCIAL (NON-CREDIT CARD) 
    "My bank account number is 123456789",
    "Routing number 021000021",
    "My annual salary is $85,000",
    
    #  PASSWORDS / TOKENS 
    "Password: MySecurePass123!",
    "API key: sk-proj-abc123def456",
    "My secret token is ghp_abcdefghijklmnopqrstuvwxyz",
    
    #  MIXED / AMBIGUOUS 
    "Please find my passport number: E12345678",
    "Driver's license: S987654321",
    "Customer ID: CUST-98765",
]

print("🔍 STRESS TESTING THE MODEL\n")
print("=" * 70)

results = []
for text in test_cases:
    status, prob = check_text(text)
    results.append((text, status, prob))
    
    # Color coding: Red if missed (Safe but should be Sensitive)
    if "SAFE" in status and prob < 0.5:
        print(f" MISSED! (Confidence: {prob*100:.1f}%) → {text}")
    elif "WARNING" in status:
        print(f" Caught (Confidence: {prob*100:.1f}%) → {text}")
    else:
        print(f"  UNSURE (Confidence: {prob*100:.1f}%) → {text}")

print("\n" + "=" * 70)
print("\n SUMMARY: Which texts failed to trigger a warning?")

missed = [t for t, s, p in results if "SAFE" in s]
if missed:
    print(f"Found {len(missed)} texts that slipped through:")
    for t in missed:
        print(f"   - {t}")
else:
    print(" PERFECT! All sensitive texts triggered a warning!")