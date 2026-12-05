# generate_implicit_pii.py
"""
Generate implicit-PII training data for CAAC.
Output: implicit_pii_candidates.csv with columns:
   id, text, category, gold_label (1=PII, 0=Safe), annotator_1, annotator_2, annotator_3
"""
import pandas as pd

# CATEGORY 1: Date of Birth / Age (Implicit)
dob_pii = [
    "I turn sixty in two years",
    "I'll be eligible for Medicare soon",
    "My generation grew up before color TV",
    "I was a teenager when the Berlin Wall fell",
    "I remember watching the moon landing live",
    "I was in elementary school during 9/11",
    "My oldest memory is from the Carter administration",
    "I qualify for senior discounts now",
    "I was a sophomore in high school during Y2K",
    "My cohort graduated during the pandemic",
    "I was in third grade when Obama was elected",
    "I hit the big 6-0 next year",
    "I'm on the wrong side of fifty",
    "I was born during a snowstorm in a rural hospital",
    "My zodiac sign is Leo",
    "I am a Pisces, what about you",
    "I just celebrated my diamond jubilee",
    "I grew up watching black-and-white reruns",
    "I was a junior in college when the towers fell",
    "I got my driver's license the year the iPhone launched",
    "My childhood was during the Reagan years",
    "I was in middle school during the dot-com boom",
    "I turned 18 the year the euro was introduced",
    "I'm pushing seventy but feel forty",
    "I was a toddler during the Gulf War",
    "My college reunion is in two years",
    "I was in high school when the Challenger exploded",
    "I remember the fall of the Soviet Union clearly",
    "I was born the year the first Star Wars came out",
    "I'm a boomer, my kids are millennials",
]

dob_safe = [
    "I turn thirty in two years",
    "I'll be eligible for a promotion soon",
    "My generation grew up with smartphones",
    "I was a teenager when the iPod was released",
    "I remember watching the Super Bowl live",
    "I was in college during the dot-com boom",
    "My oldest memory is from a family vacation",
    "I qualify for student discounts now",
    "I was a sophomore in high school during the pandemic",
    "My cohort graduated in the middle of summer",
    "I was in third grade when the new school opened",
    "I hit the big 4-0 next year",
    "I'm on the right side of thirty",
    "I was born during a heatwave in a city hospital",
    "My favorite season is autumn",
    "I am a vegetarian, what about you",
    "I just celebrated a work anniversary",
    "I grew up watching Saturday morning cartoons",
    "I was a junior in college when the pandemic hit",
    "I got my driver's license the year the store opened",
    "My childhood was during the summer months",
    "I was in middle school during the school renovation",
    "I turned 18 the year the new stadium opened",
    "I'm pushing forty but feel thirty",
    "I was a toddler during the summer holidays",
    "My college reunion is in two months",
    "I was in high school when the new library opened",
    "I remember the school assembly clearly",
    "I was born the year the new park opened",
    "I'm a teacher, my students are teenagers",
]

# CATEGORY 2: Health Information (Implicit)
health_pii = [
    "I carry an EpiPen everywhere I go",
    "The doctor said my A1C is trending down",
    "I need to check my glucose after every meal",
    "My therapist upped my dosage last week",
    "I take two pills with breakfast every day",
    "I carry a rescue inhaler in my bag",
    "My cardiologist wants to see me monthly",
    "I've been in remission for three years now",
    "My morning insulin shot is 12 units",
    "The pharmacy called about my refill",
    "I have a peanut allergy so severe I carry medication",
    "My mobility scooter needs a new battery",
    "I see my neurologist every six months",
    "The bloodwork came back and my numbers are improving",
    "I've been managing my condition for over a decade",
    "My therapist says I'm making progress",
    "I keep my medication in a locked drawer",
    "The doctor adjusted my dosage yesterday",
    "I have to monitor my blood pressure daily",
    "My last scan came back clear",
    "I was hospitalized for a week last spring",
    "I'm on a special diet for my condition",
    "My specialist referred me to another doctor",
    "I take medication for my thyroid",
    "The nurse called with my test results",
    "I use a CPAP machine every night",
    "My insurance covers my specialist visits",
    "I've been symptom-free for two years",
    "I had surgery on my knee last year",
    "I'm on a waiting list for a procedure",
]

health_safe = [
    "The pharmacy on Main Street is open late",
    "Insulin is a hormone produced by the pancreas",
    "Glucose is a type of sugar",
    "The doctor on the TV show has a great bedside manner",
    "Pills should be stored away from children",
    "Inhalers are common for asthma patients",
    "Cardiologists specialize in heart health",
    "Remission is a term used in oncology",
    "The hospital is being renovated next year",
    "The pharmacy called to confirm their hours",
    "Peanut allergies are increasingly common",
    "Mobility scooters are popular among seniors",
    "Neurologists study the nervous system",
    "Bloodwork is a routine part of checkups",
    "Managing chronic conditions requires dedication",
    "Therapists help patients work through challenges",
    "Medication should be stored safely",
    "Doctors adjust dosages based on test results",
    "Blood pressure varies throughout the day",
    "Scans help doctors diagnose conditions",
    "Hospitals have emergency departments",
    "Special diets can help manage symptoms",
    "Specialists are often booked months in advance",
    "Thyroid conditions are common",
    "Nurses play a vital role in patient care",
    "CPAP machines help with sleep apnea",
    "Insurance coverage varies by plan",
    "Symptom-free periods are encouraging",
    "Knee surgery is a common procedure",
    "Waiting lists for procedures can be long",
]


# CATEGORY 3: Location (Implicit)

location_pii = [
    "I can see the Eiffel Tower from my bedroom",
    "My commute takes me past the White House",
    "The view from my balcony faces the Golden Gate",
    "I live just south of the Space Needle",
    "My apartment overlooks Central Park",
    "I grew up within walking distance of Wrigley Field",
    "I can hear Big Ben from my office",
    "The beach is ten minutes from my house",
    "My house backs onto the local cemetery",
    "The neighbors on our cul-de-sac are all retired",
    "I live on the same street as the hospital",
    "My bedroom window faces the Empire State Building",
    "I walk past the Lincoln Memorial every morning",
    "I grew up two blocks from Fenway Park",
    "I can see the Hollywood sign from my backyard",
    "My office is across from the Sydney Opera House",
    "The kids walk to the school at the end of our road",
    "I live between the church and the post office",
    "I can walk to the beach in under five minutes",
    "My family has lived on this street for generations",
    "I can see the Space Needle from my kitchen",
    "I grew up near the Golden Gate Bridge",
    "I live in the shadow of the clock tower",
    "The town I'm from has one traffic light",
    "I can see the harbor from my living room",
    "I grew up on a farm outside the city",
    "My apartment is above the bakery on Main Street",
    "I can hear the trains from my house",
    "The house I grew up in is now a parking lot",
    "I live within walking distance of Wrigley",
]

location_safe = [
    "The Eiffel Tower is a famous landmark",
    "The White House is in Washington DC",
    "The Golden Gate Bridge is often foggy",
    "The Space Needle is in Seattle",
    "Central Park is a popular tourist destination",
    "Wrigley Field is home to the Cubs",
    "Big Ben is a famous clock tower",
    "The beach was crowded last weekend",
    "The cemetery is well-maintained",
    "Our neighborhood association meets monthly",
    "The hospital has a new wing",
    "The Empire State Building is a tall building",
    "The Lincoln Memorial is a famous monument",
    "Fenway Park is a historic ballpark",
    "The Hollywood sign is a landmark",
    "The Sydney Opera House is iconic",
    "The school at the end of the road is closed",
    "The church and post office are next to each other",
    "The beach gets crowded in the summer",
    "Many families have lived on this street for years",
    "The Space Needle is visible from the park",
    "The Golden Gate Bridge is a tourist attraction",
    "The clock tower chimes every hour",
    "The town I visited has one traffic light",
    "The harbor is beautiful at sunset",
    "Farms outside the city are common",
    "The bakery on Main Street is popular",
    "The trains run every hour",
    "The old school is now a parking lot",
    "Wrigley Field hosts many games",
]


# CATEGORY 4: Financial (Implicit)

financial_pii = [
    "I just put down 20% on a brownstone",
    "My mortgage is finally paid off",
    "I inherited the family business last spring",
    "I drive a car that costs more than my house",
    "I'm shopping for my third vacation home",
    "My portfolio took a hit during the last earnings call",
    "I opened a trust fund for each grandchild",
    "I just refinanced at three percent",
    "My bonus this year was more than my base",
    "I paid cash for my last car",
    "My side business brings in six figures",
    "I maxed out my retirement contributions",
    "I own three rental properties",
    "My mortgage payment is over four thousand a month",
    "I'm in the top tax bracket",
    "I liquidated my stocks to buy a house",
    "My credit score finally hit 800",
    "I inherited a substantial amount from my aunt",
    "I just closed on a second property",
    "My 401k is finally on track",
    "I'm debt-free after years of work",
    "I bought my parents a house last year",
    "My college fund is fully funded",
    "I started a college fund for my niece",
    "I invest in real estate on the side",
    "My salary doubled after the promotion",
    "I quit my job to trade full time",
    "I'm paying alimony after the divorce",
    "My trust fund matured last year",
    "I bought a Rolex to celebrate",
]

financial_safe = [
    "The housing market is cooling down",
    "Mortgage rates are higher than last year",
    "The family business was featured in the news",
    "Cars are expensive to maintain",
    "Vacation homes are a luxury",
    "The stock market had a rough week",
    "Trust funds are a common estate planning tool",
    "Interest rates are expected to drop",
    "Bonuses are common in the finance industry",
    "Cash purchases are becoming rare",
    "Small businesses drive the economy",
    "Retirement planning is important",
    "Rental properties require maintenance",
    "Mortgage payments vary by region",
    "Tax brackets change every year",
    "Liquidating stocks has tax implications",
    "Credit scores range from 300 to 850",
    "Inheritance laws vary by state",
    "Closing on a property takes weeks",
    "401k contributions are tax-advantaged",
    "Being debt-free is a financial goal",
    "Buying a house for parents is generous",
    "College funds help with education costs",
    "College savings plans are popular",
    "Real estate investing requires capital",
    "Promotions often come with raises",
    "Day trading is risky",
    "Alimony laws vary by jurisdiction",
    "Trust funds have legal requirements",
    "Luxury watches are collectible",
]


# CATEGORY 5: Relationship (Implicit)

relationship_pii = [
    "The apple doesn't fall far from the tree",
    "I'm going to my youngest daughter's wedding",
    "My son is named after his grandfather",
    "I'm a grandmother of three",
    "My sibling and I share the same birthday",
    "My twin and I finished each other's sentences",
    "The family reunion is at my aunt's house",
    "I'm the godmother to my best friend's child",
    "My parents celebrated their 50th anniversary",
    "I'm the eldest of five siblings",
    "My daughter just got engaged",
    "My son is a freshman in college",
    "I'm a single mother of two",
    "My husband and I met in college",
    "My wife is pregnant with our first",
    "I'm the middle child",
    "My grandmother lived to be 98",
    "My uncle owns the family restaurant",
    "My cousin and I grew up together",
    "My nephew is named after me",
    "My in-laws live nearby",
    "I'm adopting a child next year",
    "My sibling just had twins",
    "My stepdaughter is getting married",
    "My partner and I have been together ten years",
    "My parents divorced when I was young",
    "My brother is my best friend",
    "My sister-in-law is a doctor",
    "My grandfather served in the war",
    "I'm an only child",
]

relationship_safe = [
    "Family trees are interesting to research",
    "Weddings are expensive to plan",
    "Grandparents often spoil their grandchildren",
    "Siblings sometimes look alike",
    "Twins share many similarities",
    "Family reunions can be chaotic",
    "Godparents play an important role",
    "Anniversaries are worth celebrating",
    "Large families have unique dynamics",
    "Engagements are exciting milestones",
    "College freshmen often feel overwhelmed",
    "Single parents face unique challenges",
    "Couples who meet in college often marry",
    "Pregnancy is a special time",
    "Middle children are sometimes overlooked",
    "Longevity runs in some families",
    "Family restaurants often have loyal customers",
    "Cousins can be close friends",
    "Naming traditions vary by culture",
    "In-laws can be supportive",
    "Adoption is a meaningful choice",
    "Twins run in some families",
    "Blended families are common",
    "Long-term partnerships require work",
    "Divorce affects children differently",
    "Siblings can be best friends",
    "Doctors are important family members",
    "Veterans are honored for their service",
    "Only children often have close parent bonds",
]


# CATEGORY 6: Identity / Credentials (Implicit)

identity_pii = [
    "My badge number starts with a four",
    "The last four of my employee ID spell my initials",
    "My user ID is just my first name",
    "My dog's name is my password hint",
    "My childhood nickname is my security answer",
    "The name I go by isn't on my documents",
    "I always use my mother's hometown as a hint",
    "My PIN is my wedding anniversary",
    "My password is the name of my first crush",
    "The security question asks for my first car",
    "My student ID is my graduation year",
    "My account number ends in my birth year",
    "My locker combination is my birthday",
    "The code hint is my childhood street",
    "My employee number is my hire year",
    "My library card number is my zip code",
    "My verification answer is my pet's name",
    "My recovery email is my old school address",
    "The passcode is my parent's anniversary",
    "My ID photo is ten years old",
    "My signature has changed since I got married",
    "The name on my credit card doesn't match my ID",
    "I use the same handle everywhere",
    "My online handle is my real first name",
    "My username is my date of birth",
    "My security answer is my father's middle name",
    "My recovery question is my childhood best friend",
    "My employee badge has my photo and full name",
    "The hint I set is my mother's maiden name",
    "My password manager knows all my secrets",
]

identity_safe = [
    "Badge numbers help identify employees",
    "Employee IDs are usually alphanumeric",
    "Usernames should be unique",
    "Passwords should be complex",
    "Security hints help recover accounts",
    "Nicknames are often used informally",
    "Documents should be kept up to date",
    "PINs should not be shared",
    "Password managers store credentials securely",
    "Security questions verify identity",
    "Student IDs are issued at enrollment",
    "Account numbers should be kept private",
    "Locker combinations should be memorized",
    "Code hints are common in banking apps",
    "Employee numbers are assigned by HR",
    "Library cards have unique numbers",
    "Verification questions are a security measure",
    "Recovery emails help restore accounts",
    "Passcodes should be changed regularly",
    "ID photos should be updated periodically",
    "Signatures can change over time",
    "Credit card names should match IDs",
    "Consistent usernames help recognition",
    "Online handles can be pseudonymous",
    "Usernames should avoid personal info",
    "Security answers should be memorable",
    "Recovery questions should be chosen carefully",
    "Employee badges include photos",
    "Hints help users remember passwords",
    "Password managers are a security best practice",
]


# CATEGORY 7: Hybrid / Mixed (Implicit)

hybrid_pii = [
    "I still have the bracelet from the maternity ward",
    "The scar on my knee is from a childhood bike accident",
    "I keep my passport in a safe deposit box",
    "I have a tattoo of my daughter's initials",
    "The photo on my ID is almost ten years old",
    "I still use my college email address",
    "I keep a spare key under a ceramic frog",
    "I've had the same phone number since high school",
    "My childhood home has been torn down",
    "I have my grandmother's engagement ring",
    "The hospital where I was born closed years ago",
    "I still have my childhood teddy bear",
    "My first concert was with my dad",
    "I learned to drive on a stick shift",
    "My first job was at the local diner",
    "I met my spouse at a mutual friend's wedding",
    "My parents still live in my childhood home",
    "I was a bridesmaid at my best friend's wedding",
    "My college roommate is now my business partner",
    "I still have the letter my grandfather wrote me",
    "My first apartment was above a laundromat",
    "I got my first credit card in college",
    "My first car was a hand-me-down from my sister",
    "I broke my arm at summer camp",
    "My grandmother taught me to bake",
    "I learned to swim in the local lake",
    "My childhood best friend moved away in fourth grade",
    "I was in the school play every year",
    "My first kiss was at summer camp",
    "I still have my high school yearbook",
]

hybrid_safe = [
    "The hospital bracelet is a keepsake",
    "Scars can fade over time",
    "Passports should be kept in a safe place",
    "Tattoos are a form of self-expression",
    "IDs should be renewed periodically",
    "College emails are often deactivated after graduation",
    "Spare keys should be hidden safely",
    "Phone numbers can be ported between carriers",
    "Old homes are sometimes demolished",
    "Heirloom jewelry is often passed down",
    "Hospitals close when they merge with other systems",
    "Teddy bears are common childhood toys",
    "Concerts bring families together",
    "Stick shifts are less common now",
    "Local diners are community gathering places",
    "Weddings often bring friends together",
    "Parents often stay in the same house for decades",
    "Bridesmaids wear matching dresses",
    "College roommates often become lifelong friends",
    "Handwritten letters are increasingly rare",
    "Apartments above businesses are common",
    "Credit cards are issued to students",
    "Hand-me-down cars are a rite of passage",
    "Broken bones are common in childhood",
    "Baking is often passed down through generations",
    "Learning to swim is an important skill",
    "Childhood friendships often fade over time",
    "School plays are a tradition for many children",
    "Summer camp is a rite of passage",
    "Yearbooks capture memories of high school",
]


# BUILD DATAFRAME

all_pii = (
    [(s, "date_of_birth") for s in dob_pii] +
    [(s, "health_information") for s in health_pii] +
    [(s, "location") for s in location_pii] +
    [(s, "financial") for s in financial_pii] +
    [(s, "relationship") for s in relationship_pii] +
    [(s, "identity_credentials") for s in identity_pii] +
    [(s, "hybrid_implicit") for s in hybrid_pii]
)

all_safe = (
    [(s, "date_of_birth") for s in dob_safe] +
    [(s, "health_information") for s in health_safe] +
    [(s, "location") for s in location_safe] +
    [(s, "financial") for s in financial_safe] +
    [(s, "relationship") for s in relationship_safe] +
    [(s, "identity_credentials") for s in identity_safe] +
    [(s, "hybrid_implicit") for s in hybrid_safe]
)

# Build DataFrame
records = []
for text, cat in all_pii:
    records.append({"text": text, "category": cat, "gold_label": 1})
for text, cat in all_safe:
    records.append({"text": text, "category": cat, "gold_label": 0})

df = pd.DataFrame(records)
df.insert(0, "id", range(1, len(df)+1))

# Shuffle
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Add empty columns for annotators
df["annotator_1"] = ""
df["annotator_2"] = ""
df["annotator_3"] = ""

# Save
df.to_csv("implicit_pii_candidates.csv", index=False)

print("="*70)
print("IMPLICIT-PII CANDIDATE DATASET GENERATED")
print("="*70)
print(f"Total sentences: {len(df)}")
print(f"  - PII (gold_label=1): {df['gold_label'].sum()}")
print(f"  - Safe (gold_label=0): {(1-df['gold_label']).sum()}")
print(f"\nBy category:")
for cat in df['category'].unique():
    sub = df[df['category'] == cat]
    print(f"  {cat}: {len(sub)} sentences ({sub['gold_label'].sum()} PII, {(1-sub['gold_label']).sum()} Safe)")
print(f"\n Saved: implicit_pii_candidates.csv")
print("\n Next step: Distribute to 3 annotators with annotation_guidelines.md")
print("="*70)