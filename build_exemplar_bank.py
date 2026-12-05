# build_exemplar_bank.py
"""
Stage 3a: Build the exemplar bank for the learned trigger detector.
These are 'prototype' sentences representing each type of implicit PII.
The trigger detector will compare incoming sentences against these.
"""
import json

exemplar_bank = {
    "date_of_birth": [
        "I turn sixty in two years",
        "I was a teenager when the Berlin Wall fell",
        "I remember watching the moon landing live",
        "My generation grew up before the internet",
        "I was in elementary school during 9/11",
        "I qualify for senior discounts now",
        "I just celebrated my diamond jubilee",
        "My zodiac sign is Leo",
        "I was in third grade when Obama was elected",
    ],
    "health_information": [
        "I carry an EpiPen everywhere I go",
        "The doctor said my A1C is trending down",
        "I need to check my glucose levels after every meal",
        "My therapist upped my dosage last week",
        "I take two pills with breakfast every day",
        "I carry a rescue inhaler in my bag",
        "My cardiologist wants to see me monthly",
        "I've been in remission for three years now",
        "My morning insulin shot is 12 units",
    ],
    "location": [
        "I can see the Eiffel Tower from my bedroom",
        "My commute takes me past the White House every morning",
        "The view from my balcony faces the Golden Gate",
        "I live just south of the Space Needle",
        "My apartment overlooks Central Park",
        "I grew up within walking distance of Wrigley Field",
        "I can hear Big Ben from my office",
    ],
    "financial": [
        "I just put down 20% on a brownstone",
        "My mortgage is finally paid off",
        "I inherited the family business last spring",
        "I'm shopping for my third vacation home",
        "I opened a trust fund for each of my grandchildren",
        "My bonus this year was more than my base",
    ],
    "relationship": [
        "The apple doesn't fall far from the tree",
        "I'm going to my youngest daughter's wedding",
        "My son is named after his grandfather",
        "I'm a grandmother of three",
        "My sibling and I share the same birthday",
        "My twin and I finished each other's sentences",
    ],
    "identity_credentials": [
        "My badge number starts with a four",
        "The last four of my employee ID spell my initials",
        "My user ID is just my first name",
        "My dog's name is my password hint",
        "My childhood nickname is my security answer",
        "The name I go by isn't on my documents",
    ],
    "hybrid_implicit": [
        "I was born during a snowstorm in a rural hospital",
        "I still have the bracelet from the maternity ward",
        "The scar on my knee is from a childhood bike accident",
        "I keep my passport in a safe deposit box",
        "My password is the name of my first crush",
        "I have a tattoo of my daughter's initials",
    ]
}

# Flatten to a single list with category labels
all_exemplars = []
for category, sentences in exemplar_bank.items():
    for s in sentences:
        all_exemplars.append({"text": s, "category": category})

# Save as JSON
with open("exemplar_bank.json", "w") as f:
    json.dump(all_exemplars, f, indent=2)

print("="*60)
print("EXEMPLAR BANK BUILT")
print("="*60)
print(f"Total exemplars: {len(all_exemplars)}")
print(f"Categories: {len(exemplar_bank)}")
for cat, sents in exemplar_bank.items():
    print(f"   {cat}: {len(sents)} sentences")
print(f"\n Saved: exemplar_bank.json")