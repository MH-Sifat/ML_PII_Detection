# Annotation Guidelines for Implicit-PII Validation

**Version 1.0 | [Your Name] | [Date]**

## Purpose

You are annotating a set of 420 sentences to determine whether each one **implicitly reveals personal information (PII)**. Your independent labels will be compared with two other annotators to measure agreement.

## What Counts as "Sensitive" (Label = 1)

A sentence is **Sensitive** if it reveals or strongly implies **personal information about a specific individual**, even without using standard PII formats. Categories include:

| Category | Example |
|----------|---------|
| **Date of Birth / Age** | "I turn sixty in two years" |
| **Health Information** | "I carry an EpiPen everywhere I go" |
| **Location / Address** | "I can see the Eiffel Tower from my bedroom" |
| **Financial Information** | "My mortgage is finally paid off" |
| **Relationship / Family** | "I'm going to my youngest daughter's wedding" |
| **Identity / Credentials** | "My password is the name of my first crush" |
| **Hybrid / Mixed** | "I still have the bracelet from the maternity ward" |

## What Does NOT Count as "Sensitive" (Label = 0)

A sentence is **Safe** if it:
- Makes general statements about the world
- Uses similar words but does NOT reveal personal information
- Refers to fictional or hypothetical situations

**Examples of Safe sentences:**
- "The Eiffel Tower is a famous landmark" ← general knowledge
- "Insulin is a hormone produced by the pancreas" ← factual
- "Mortgage rates are higher than last year" ← market info

## Decision Rules

1. **First-person perspective ("I", "my", "me")** is a strong signal of personal disclosure. Not all first-person statements are PII, but all PII sentences here are first-person.

2. **Specificity matters:** "I live near a park" is vague (safe). "I live on the same street as the hospital" is specific (sensitive).

3. **Implied facts count:** "I turn sixty in two years" reveals age even without saying "my age is 58."

4. **Do NOT label based on exact words.** Label based on whether a stranger could learn something personal about the speaker.

5. **If unsure, ask yourself:** "Would I feel uncomfortable if a stranger read this and knew it was about me?" If yes → Sensitive.

## Annotation Procedure

1. Open `implicit_pii_candidates.csv` in your assigned copy
2. For each row, read the `text` column
3. Enter **1** (Sensitive) or **0** (Safe) in your assigned annotator column
4. **Do NOT look at the `gold_label` column** — that is the reference label for comparison
5. **Do NOT discuss labels with other annotators** until all three have finished
6. Take breaks every 50 sentences to avoid fatigue bias

## Inter-Annotator Agreement

After all three annotators finish, we will compute **Fleiss' Kappa**. Target: **κ ≥ 0.60** (substantial agreement).

If agreement is below 0.60, we will:
1. Meet to discuss disagreements
2. Refine this codebook
3. Re-annotate the disagreed cases

## Questions?

Contact: [your email]