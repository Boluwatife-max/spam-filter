"""Data augmentation: synthetic Nigerian messages, used for TRAINING ONLY.

Scams sent from ordinary phone numbers are rare in ExAIS, so we generate some.
Ordinary messages that mention money or banks are generated too, so that the
model does not learn that every such word means spam.
"""
import itertools
import random

import pandas as pd

SCAMS = [
    "Dear customer your {bank} account has been blocked. Call {phone} to reactivate",
    "Your BVN has been suspended. Send your BVN and {secret} to {phone} now",
    "Congrats! Your number won {money} in the {bank} promo. Call {phone} to claim",
    "I sent you a code by mistake, abeg forward the {secret} to me",
    "You are shortlisted for a job at {firm}. Pay {money} for form to {phone}",
    "Invest {money} today and get double in 24 hours. WhatsApp {phone}",
    "Mummy this is my new number. I need {money} urgently, send am to {account}",
    "Your parcel is held at customs. Pay {money} to {account} to release it",
    "Instant loan of {money} without collateral. Click {link} to apply",
    "Your ATM card will expire today. Click {link} to update your details",
]
NORMAL = [
    "I don send the {money} to your account, check am",
    "Please can you lend me {money}? I go pay you back on Friday",
    "Abeg send me your account number make I refund you",
    "My {bank} app is not working, can we meet at the ATM",
    "The handout is {money}, pay the course rep before class",
    "Call me when you see this, it is urgent",
    "Congrats on your result! You did well",
    "This is my new number, save it. See you in class",
    "Did you get the job at {firm}? Let me know",
    "Mummy has sent the school fees, confirm when it enters",
]
SLOTS = {
    "bank": ["GTBank", "Access", "UBA", "Zenith", "First Bank", "Opay"],
    "money": ["N5,000", "N20,000", "N150,000", "N500,000", "5k", "2 million"],
    "phone": ["08031112222", "09054443333", "07067778888"],
    "secret": ["OTP", "PIN", "6 digit code"],
    "firm": ["NNPC", "Dangote", "MTN", "Shell"],
    "account": ["0123456789 Opay", "2233445566 GTB"],
    "link": ["bit.ly/ng-claim", "www.ng-verify.xyz"],
}


def synthetic(per_template: int = 8, seed: int = 0) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for templates, label in [(SCAMS, 1), (NORMAL, 0)]:
        for template, _ in itertools.product(templates, range(per_template)):
            text = template.format(**{k: rng.choice(v) for k, v in SLOTS.items()})
            rows.append({
                "text": text,
                "sender_type": "phone",
                "time_of_day": rng.choice(["morning", "afternoon", "evening",
                                           "night"]),
                "replied_before": "no" if label else rng.choice(["yes", "no"]),
                "is_spam": label,
            })
    return pd.DataFrame(rows)
