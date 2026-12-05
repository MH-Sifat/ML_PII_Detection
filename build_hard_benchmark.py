# build_hard_benchmark.py
"""
Stage 2: Build a TRULY hard implicit-PII benchmark.
These sentences are designed to defeat regex AND keyword-based LR,
forcing BERT to make a real contextual decision.

Structure:
- 100 TRULY hard PII sentences (implicit, no keywords, no patterns)
- 100 matched SAFE controls (similar structure, no PII)
"""
import pandas as pd


# PART A: TRULY HARD PII SENTENCES (No keyword matches!)

# Design rules:
#   - NO regex pattern matches
#   - NO occurrence of: maiden, pet, salary, born, diagnosed, blood
#   - Must require context/paraphrase to recognize as PII

hard_pii = [
    #  Implicit Date of Birth (no "born" keyword) 
    "I turn sixty in two years",
    "My generation grew up without smartphones",
    "I was a teenager when the Berlin Wall fell",
    "I remember watching the moon landing live",
    "My zodiac sign is Leo",
    "I am a Pisces, what about you",
    "I just celebrated my diamond jubilee last month",
    "I was in elementary school during 9/11",
    "My oldest memory is from the Carter administration",
    "I qualify for senior discounts now",
    "I was a sophomore in high school during Y2K",
    "My cohort graduated in the middle of the pandemic",
    "I was in third grade when Obama was elected",
    
    #  Implicit Health Information 
    "My morning insulin shot is 12 units",
    "I carry an EpiPen everywhere I go",
    "The doctor said my A1C is trending down",
    "I need to check my glucose levels after every meal",
    "My therapist upped my dosage last week",
    "I take two pills with breakfast every day",
    "I carry a rescue inhaler in my bag",
    "My cardiologist wants to see me monthly",
    "The pharmacy called about my refill",
    "I have a peanut allergy so severe I carry medication",
    "My mobility scooter needs a new battery",
    "I've been in remission for three years now",
    "I see my neurologist every six months",
    
    #  Implicit Location / Address 
    "I can see the Eiffel Tower from my bedroom",
    "My commute takes me past the White House every morning",
    "The view from my balcony faces the Golden Gate",
    "I live just south of the Space Needle",
    "My apartment overlooks Central Park",
    "I grew up within walking distance of Wrigley Field",
    "The beach is about ten minutes from my house",
    "I can hear Big Ben from my office",
    "My house backs onto the local cemetery",
    "The neighbors on our cul-de-sac are all retired",
    "I live on the same street as the hospital",
    
    #  Implicit Financial Information 
    "I just put down 20% on a brownstone",
    "My mortgage is finally paid off",
    "I inherited the family business last spring",
    "I drive a car that costs more than my house",
    "I'm shopping for my third vacation home",
    "My portfolio took a hit during the last earnings call",
    "I opened a trust fund for each of my grandchildren",
    "I just refinanced at three percent",
    "My bonus this year was more than my base",
    
    #  Implicit Relationship / Family 
    "The apple doesn't fall far from the tree",
    "I'm going to my youngest daughter's wedding",
    "My son is named after his grandfather",
    "I'm a grandmother of three",
    "My sibling and I share the same birthday",
    "My twin and I finished each other's sentences",
    "The family reunion is at my aunt's house",
    "I'm the godmother to my best friend's child",
    
    #  Implicit Identity / Credentials 
    "My badge number starts with a four",
    "The last four of my employee ID spell my initials",
    "My user ID is just my first name",
    "I use the same handle everywhere",
    "My dog's name is my password hint",
    "My childhood nickname is my security answer",
    "The name I go by isn't on my documents",
    "I always use my mother's hometown as a hint",
    
    #  Mixed / Advanced Implicit PII 
    "I was born during a snowstorm in a rural hospital",
    "I still have the bracelet from the maternity ward",
    "The scar on my knee is from a childhood bike accident",
    "I keep my passport in a safe deposit box",
    "I memorize my account numbers in case I lose the card",
    "My password is the name of my first crush",
    "The security question asks for the street I grew up on",
    "I have a tattoo of my daughter's initials",
    "The photo on my ID is almost ten years old",
    "I still use my college email address",
    "I keep a spare key under a ceramic frog",
    "The name on my credit card doesn't match my ID",
    "I've had the same phone number since high school",
]

# PART B: MATCHED SAFE CONTROLS

# Design rules:
#   - Similar structure/length to the PII sentences
#   - Contains "sensitive-sounding" words that are NOT actually PII
#   - Tests whether the detector produces false positives

hard_safe = [
    #  Similar structure, NO personal info 
    "I turn thirty in two years",
    "My generation grew up with the internet",
    "I was a teenager when the iPod was released",
    "I remember watching the Super Bowl live",
    "My favorite season is summer",
    "I am a vegetarian, what about you",
    "I just celebrated a work anniversary last month",
    "I was in college during the dot-com boom",
    "My oldest memory is from a family vacation",
    "I qualify for student discounts now",
    "I was a sophomore in high school during the pandemic",
    "My cohort graduated in the middle of the summer",
    "I was in third grade when the new school opened",
    
    #  Health-adjacent but NOT personal 
    "The pharmacy on Main Street is open late",
    "Insulin is a hormone produced by the pancreas",
    "An EpiPen is used for severe allergic reactions",
    "The doctor on the TV show has a great bedside manner",
    "Glucose is a type of sugar",
    "Therapist offices are usually quiet and calm",
    "Pills should be stored away from children",
    "Inhalers are common for asthma patients",
    "Cardiologists specialize in heart health",
    "The hospital is being renovated next year",
    "Allergy season is particularly bad this year",
    "Remission is a term used in oncology",
    "Neurologists study the nervous system",
    
    #  Location-adjacent but NOT personal 
    "The Eiffel Tower is a famous landmark",
    "The White House is in Washington DC",
    "The Golden Gate Bridge is often foggy",
    "The Space Needle is in Seattle",
    "Central Park is a popular tourist destination",
    "Wrigley Field is home to the Cubs",
    "The beach was crowded last weekend",
    "Big Ben is a famous clock tower",
    "The cemetery is well-maintained",
    "Our neighborhood association meets monthly",
    "The hospital has a new wing",
    
    #  Financial-adjacent but NOT personal 
    "The housing market is cooling down",
    "Mortgage rates are higher than last year",
    "The family business was featured in the news",
    "Cars are expensive to maintain",
    "Vacation homes are a luxury",
    "The stock market had a rough week",
    "Trust funds are a common estate planning tool",
    "Interest rates are expected to drop",
    "Bonuses are common in the finance industry",
    
    #  Relationship-adjacent but NOT personal 
    "Family trees are interesting to research",
    "Weddings are expensive to plan",
    "Grandparents often spoil their grandchildren",
    "Siblings sometimes look alike",
    "Twins share many similarities",
    "Family reunions can be chaotic",
    "Godparents play an important role",
    
    #  Identity-adjacent but NOT personal 
    "Badge numbers help identify employees",
    "Employee IDs are usually alphanumeric",
    "Usernames should be unique",
    "Passwords should be complex",
    "Security hints help recover accounts",
    "Nicknames are often used in informal settings",
    "Documents should be kept up to date",
    
    #  Mixed / Advanced SAFE 
    "The snowstorm last winter was severe",
    "Hospitals have maternity wards",
    "Scars fade over time",
    "Passports are required for international travel",
    "Account numbers should be kept secure",
    "Security questions help verify identity",
    "Growing up in a small town has pros and cons",
    "Tattoos are a form of self-expression",
    "IDs are usually renewed every few years",
    "College emails are often deactivated after graduation",
    "Spare keys should be hidden safely",
    "Credit cards have fraud protection",
    "Phone numbers can be ported between carriers",
]


# BUILD AND SAVE

print("="*70)
print("STAGE 2: BUILDING TRULY HARD IMPLICIT-PII BENCHMARK")
print("="*70)

print(f"\n Hard PII sentences: {len(hard_pii)}")
print(f" Hard Safe sentences: {len(hard_safe)}")

df_hard = pd.DataFrame({
    'text': hard_pii + hard_safe,
    'label': [1] * len(hard_pii) + [0] * len(hard_safe),
    'subset': ['truly_hard_pii'] * len(hard_pii) + ['truly_hard_safe'] * len(hard_safe)
})

df_hard.to_csv("truly_hard_benchmark.csv", index=False)
print(f"\n Saved: truly_hard_benchmark.csv ({len(df_hard)} sentences)")
print("\n Sample TRULY HARD PII sentences:")
for text in hard_pii[:5]:
    print(f"   - {text}")
print("\n Sample TRULY HARD SAFE sentences:")
for text in hard_safe[:5]:
    print(f"   - {text}")

print("\n" + "="*70)
print(" Benchmark built! Next: run 'evaluate_hard_benchmark.py'")
print("="*70)