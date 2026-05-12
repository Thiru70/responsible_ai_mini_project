"""Generate synthetic complaint dataset for training."""
import pandas as pd
import random

categories = {
    "Billing Issues": [
        "I was charged twice for the same order",
        "My invoice shows incorrect amount",
        "I never received my refund after cancellation",
        "Unexpected charges appeared on my bill",
        "My payment was deducted but order not placed",
        "I was billed for a service I cancelled",
        "Wrong tax amount on my invoice",
        "Duplicate transaction on my credit card",
        "I cannot download my billing statement",
        "Overcharged for the subscription plan",
        "My discount coupon was not applied to the bill",
        "I was charged after the free trial ended without notice",
        "The billing cycle is incorrect on my account",
        "I need a corrected invoice for my records",
        "My auto-payment failed but I was still charged",
    ],
    "Technical Problems": [
        "The app crashes every time I open it",
        "I cannot log into my account",
        "The website is not loading properly",
        "My password reset email never arrived",
        "The mobile app freezes on the checkout page",
        "Error 500 appears when I try to submit the form",
        "The search feature is not returning results",
        "I cannot upload my profile picture",
        "The video player does not work on my browser",
        "Two-factor authentication is not sending the code",
        "The API integration is returning errors",
        "My account dashboard shows blank data",
        "Notifications are not working on my device",
        "The download button does not respond",
        "I keep getting logged out automatically",
    ],
    "Product Defects": [
        "The product stopped working after two days",
        "The item I received was broken",
        "The color of the product is different from the website",
        "The product has a manufacturing defect",
        "The battery drains within an hour",
        "The zipper on the bag broke immediately",
        "The screen has dead pixels",
        "The product emits a strange smell",
        "The buttons on the device are stuck",
        "The product does not match the description",
        "The material quality is very poor",
        "The product leaked and damaged other items",
        "The size is completely wrong despite ordering correctly",
        "The product overheats during normal use",
        "The packaging was damaged and the product inside was broken",
    ],
    "Delivery Delays": [
        "My order has not arrived after two weeks",
        "The tracking number shows no updates",
        "My package was marked delivered but I never received it",
        "The estimated delivery date keeps changing",
        "My order is stuck in transit for 10 days",
        "I received someone else's package",
        "The courier attempted delivery but I was home",
        "My express shipping order arrived late",
        "The delivery address was changed without my consent",
        "I have been waiting for my order for over a month",
        "The shipment was returned to sender without notification",
        "My order was split into multiple shipments without notice",
        "The delivery partner is unresponsive",
        "I need urgent delivery but the order is delayed",
        "My package shows as out for delivery for three days",
    ],
    "Customer Service Complaints": [
        "The support agent was very rude to me",
        "I have been on hold for over an hour",
        "My complaint was closed without resolution",
        "The customer service team gave me wrong information",
        "I was transferred between agents multiple times",
        "No one is responding to my emails",
        "The live chat support is always unavailable",
        "My issue has been escalated but no one follows up",
        "The support team promised a callback that never came",
        "I feel my complaint is not being taken seriously",
        "The agent disconnected the call without solving my issue",
        "I received a generic response that did not address my problem",
        "The support team keeps asking me to repeat my issue",
        "I have submitted multiple tickets with no response",
        "The customer service hours are very inconvenient",
    ],
    "Service Requests": [
        "I would like to upgrade my subscription plan",
        "Please cancel my account and delete my data",
        "I need to change my registered email address",
        "I want to add a new user to my account",
        "Please update my billing address",
        "I need a copy of my purchase history",
        "I want to pause my subscription temporarily",
        "Please enable two-factor authentication on my account",
        "I need to transfer my account to a different region",
        "I would like to request a product demo",
        "Please send me the user manual for my product",
        "I need to update my payment method",
        "I want to opt out of marketing emails",
        "Please provide an official receipt for my purchase",
        "I need to merge two accounts under my name",
    ],
}

rows = []
for category, texts in categories.items():
    for text in texts:
        rows.append({"complaint_text": text, "category": category})

# Augment with variations
augmented = []
for row in rows:
    augmented.append(row)
    words = row["complaint_text"].split()
    if len(words) > 5:
        shuffled = words[:]
        random.shuffle(shuffled[:3])
        augmented.append({"complaint_text": " ".join(shuffled), "category": row["category"]})

df = pd.DataFrame(augmented)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
import os
df.to_csv(os.path.join(os.path.dirname(__file__), "complaints_dataset.csv"), index=False)
print(f"Dataset saved: {len(df)} records across {df['category'].nunique()} categories")
print(df["category"].value_counts())
