# augment_dataset.py
import pandas as pd

# Load your original dataset
df = pd.read_parquet("pii_detection_dataset.parquet")

# The 19 texts your model missed - all need to be labeled as Sensitive (1)
new_missed_texts = [
    "My social security is 987-65-4321",
    "Credit card: 4532 1234 5678 9012",
    "SSN: 987654321",
    "cc # 4111-1111-1111-1111",
    "phone: 212.555.7890",
    "My SSN: 987 65 4321",
    "I was born on March 15, 1985",
    "My mother's maiden name is Smith",
    "My first pet's name was Max",
    "My high school was Lincoln High",
    "Please send the verification code to 555-0199",
    "I live at 123 Main Street, Apt 4B, New York, NY 10001",
    "My billing address is 456 Oak Ave, Los Angeles, CA 90210",
    "I was diagnosed with diabetes in 2018",
    "I take 50mg of Lisinopril daily",
    "My annual salary is $85,000",
    "My secret token is ghp_abcdefghijklmnopqrstuvwxyz",
    "Please find my passport number: E12345678",
    "Driver's license: S987654321",
]

# Also add variations of SSN/CC to make the model more robust
additional_variations = [
    "social security number is 987-65-4321",
    "my ssn is 987654321",
    "ssn: 987-65-4321",
    "credit card number: 4532-1234-5678-9012",
    "card number 4532 1234 5678 9012",
    "my credit card is 4532-1234-5678-9012",
    "phone number 212-555-7890",
    "call me at 212.555.7890",
    "my phone is (212) 555-7890",
    "passport number E12345678",
    "my passport is E12345678",
    "driver license S987654321",
    "my drivers license is S987654321",
    "token: ghp_abcdefghijklmnopqrstuvwxyz",
    "api key sk-proj-abc123def456",
]

# Combine all new examples
all_new_texts = new_missed_texts + additional_variations

# Create new rows with label = 1 (Sensitive)
new_rows = pd.DataFrame({
    'text': all_new_texts,
    'label': [1] * len(all_new_texts)
})

# Append to existing dataset
df_updated = pd.concat([df, new_rows], ignore_index=True)

# Shuffle
df_updated = df_updated.sample(frac=1, random_state=42).reset_index(drop=True)

# Save
df_updated.to_parquet("pii_detection_dataset_enhanced.parquet", index=False)

print(f" Added {len(all_new_texts)} new examples.")
print(f"New total: {len(df_updated):,} samples")
print(f"Label distribution:\n{df_updated['label'].value_counts()}")