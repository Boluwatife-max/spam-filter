"""'Explain why': simple warning-sign rules.

These are hints shown next to the model's verdict. They are NOT how the model
decides, and they can be wrong (e.g. a bank saying "never share your PIN").
"""
import re

RULES = [
    ("Mentions a prize, grant, loan or easy money",
     r"\b(won|winner|prize|promo|grant|loan|lottery|jackpot|claim|reward|double|"
     r"earn|invest\w*|inheritance)\b"),
    ("Mentions a private code or identity detail (OTP, PIN, BVN, NIN, password)",
     r"\b(otp|pin|bvn|nin|cvv|password|verification (code|number)|\d[- ]digit code|"
     r"card number)\b"),
    ("Pushes you to act fast, or threatens you",
     r"\b(urgent\w*|immediately|now|today|quick\w*|blocked|suspended|restrict\w*|"
     r"expire\w*|final warning)\b"),
    ("Asks you to send or pay money",
     r"\b(send|pay|transfer|fee)\b.{0,40}(\bfee\b|\bmoney\b|n\d|\b\d+k\b|\baccount\b|\d,\d{3})"
     r"|\bprocessing fee\b"),
    ("Contains a link",
     r"(https?://|http : //|www\.|bit\.ly|\b[\w-]+\.(xyz|site|top|click)\b)"),
    ("Asks you to call, reply or message a number",
     r"\b(call|ring|text|whatsapp|sms|send)\b.{0,30}\b(\d{11}|\d{3,5})\b|"
     r"\b(message|chat) me\b|\bcall now\b"),
]
FREE_MAIL = ("gmail.com", "yahoo.com", "hotmail.com", "outlook.com")
ORGS = r"\b(bank|gtb|gtbank|uba|zenith|access|opay|cbn|efcc|nnpc|mtn|government)\b"


def warning_signs(text: str) -> list:
    t = text.lower()
    return [name for name, pattern in RULES if re.search(pattern, t)]


def sender_signs(address: str, text: str) -> list:
    domain = address.lower().strip().rstrip(">").split("@")[-1]
    if domain in FREE_MAIL and re.search(ORGS, f"{address} {text}".lower()):
        return ["Speaks for an organisation but uses a free email address"]
    return []


ADVICE = ("Don't send money, codes or card details, and don't open links. Confirm "
          "with the person or organisation using a number or website you already know.")
