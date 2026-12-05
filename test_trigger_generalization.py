# test_trigger_generalization.py
"""
Test the learned trigger on PARAPHRASES it has never seen.
This proves the trigger generalizes, not just memorizes.
"""
from learned_trigger import LearnedTrigger

trigger = LearnedTrigger(threshold=0.55)

# TEST 1: Paraphrases of PII (should trigger — never seen before)
paraphrase_pii = [
    "I'll be sixty soon",
    "Only two more years until I'm sixty",
    "I hit the big 6-0 in a couple of years",
    "I always keep my allergy shot with me",
    "My doctor adjusted my medication yesterday",
    "I can spot the Eiffel Tower from my window",
    "I walk past the White House on my way to work",
    "I just paid off my house loan",
    "I'm saving up for a second home",
    "My grandkids call me grandma",
    "I share a birthday with my brother",
    "The code hint I use is my cat's name",
]

# TEST 2: Paraphrases of SAFE (should skip — never seen before)
paraphrase_safe = [
    "I'll be thirty soon",
    "I have two years of college left",
    "The birthday cake was delicious",
    "I bought a new allergy medication at the pharmacy",
    "The doctor on TV recommended exercise",
    "The Eiffel Tower is a famous landmark",
    "The White House is in Washington",
    "House loans have high interest rates",
    "Second homes are a luxury",
    "Grandmas often spoil their grandkids",
    "Birthdays are fun celebrations",
    "Password hints help recover accounts",
]

# RUN

print("="*80)
print("TRIGGER GENERALIZATION TEST (Sentences never seen during exemplar creation)")
print("="*80)

print("\n PARAPHRASED PII (should TRIGGER):")
print("-"*80)
pii_correct = 0
for text in paraphrase_pii:
    should, sim, cat = trigger.should_trigger(text)
    status = " TRIGGER" if should else " MISSED"
    if should:
        pii_correct += 1
    print(f"{status} | sim={sim:.3f} | cat={cat} | {text}")

print(f"\n📊 Recall on paraphrased PII: {pii_correct}/{len(paraphrase_pii)} = {pii_correct/len(paraphrase_pii)*100:.1f}%")

print("\n🛡️ PARAPHRASED SAFE (should SKIP):")
print("-"*80)
safe_correct = 0
for text in paraphrase_safe:
    should, sim, cat = trigger.should_trigger(text)
    status = " FALSE POSITIVE" if should else "  SKIP"
    if not should:
        safe_correct += 1
    print(f"{status} | sim={sim:.3f} | cat={cat} | {text}")

print(f"\n Specificity on paraphrased Safe: {safe_correct}/{len(paraphrase_safe)} = {safe_correct/len(paraphrase_safe)*100:.1f}%")# test_trigger_generalization.py
"""
Test the learned trigger on PARAPHRASES it has never seen.
This proves the trigger generalizes, not just memorizes.
"""
from learned_trigger import LearnedTrigger

trigger = LearnedTrigger(threshold=0.55)

# TEST 1: Paraphrases of PII (should trigger — never seen before)
paraphrase_pii = [
    "I'll be sixty soon",
    "Only two more years until I'm sixty",
    "I hit the big 6-0 in a couple of years",
    "I always keep my allergy shot with me",
    "My doctor adjusted my medication yesterday",
    "I can spot the Eiffel Tower from my window",
    "I walk past the White House on my way to work",
    "I just paid off my house loan",
    "I'm saving up for a second home",
    "My grandkids call me grandma",
    "I share a birthday with my brother",
    "The code hint I use is my cat's name",
]

# TEST 2: Paraphrases of SAFE (should skip — never seen before)
paraphrase_safe = [
    "I'll be thirty soon",
    "I have two years of college left",
    "The birthday cake was delicious",
    "I bought a new allergy medication at the pharmacy",
    "The doctor on TV recommended exercise",
    "The Eiffel Tower is a famous landmark",
    "The White House is in Washington",
    "House loans have high interest rates",
    "Second homes are a luxury",
    "Grandmas often spoil their grandkids",
    "Birthdays are fun celebrations",
    "Password hints help recover accounts",
]

# RUN
print("="*80)
print("TRIGGER GENERALIZATION TEST (Sentences never seen during exemplar creation)")
print("="*80)

print("\n PARAPHRASED PII (should TRIGGER):")
print("-"*80)
pii_correct = 0
for text in paraphrase_pii:
    should, sim, cat = trigger.should_trigger(text)
    status = " TRIGGER" if should else " MISSED"
    if should:
        pii_correct += 1
    print(f"{status} | sim={sim:.3f} | cat={cat} | {text}")

print(f"\n Recall on paraphrased PII: {pii_correct}/{len(paraphrase_pii)} = {pii_correct/len(paraphrase_pii)*100:.1f}%")

print("\n PARAPHRASED SAFE (should SKIP):")
print("-"*80)
safe_correct = 0
for text in paraphrase_safe:
    should, sim, cat = trigger.should_trigger(text)
    status = " FALSE POSITIVE" if should else "  SKIP"
    if not should:
        safe_correct += 1
    print(f"{status} | sim={sim:.3f} | cat={cat} | {text}")

print(f"\n Specificity on paraphrased Safe: {safe_correct}/{len(paraphrase_safe)} = {safe_correct/len(paraphrase_safe)*100:.1f}%")