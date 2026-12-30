"""Email spam filter: Enron-Spam (public, English) + made-up Nigerian examples.

Run: python email_model.py   to evaluate.
"""
import io
import random
import re
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from augment import synthetic

URL = ("https://raw.githubusercontent.com/MWiechmann/enron_spam_data/"
       "e73c300263040f84b954e969ac06821c31cff47a/enron_spam_data.zip")
ZIP_PATH = Path(__file__).parent / "data" / "enron.zip"


def load_email(n: int = 12000, seed: int = 0) -> pd.DataFrame:
    """A sample of n unique emails, small enough for free hosting."""
    if not ZIP_PATH.exists():
        ZIP_PATH.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL, timeout=120) as r:
            ZIP_PATH.write_bytes(r.read())
    with zipfile.ZipFile(ZIP_PATH) as z:
        d = pd.read_csv(io.BytesIO(z.read("enron_spam_data.csv")))
    d = pd.DataFrame({"subject": d["Subject"].fillna(""),
                      "body": d["Message"].fillna("").str[:3000],
                      "is_spam": (d["Spam/Ham"] == "spam").astype(int)})
    key = (d.subject + d.body).str.lower().str.replace(r"\d+", "0", regex=True)
    d = d[~key.duplicated()]
    return d.sample(n, random_state=seed).reset_index(drop=True)


def nigerian_email(seed: int = 0) -> pd.DataFrame:
    """Template-based Nigerian messages dressed up as emails (training only)."""
    s = synthetic(20, seed)
    rng = random.Random(seed)
    subjects = ["Important", "Hello", "Please read", "Update", ""]
    return pd.DataFrame({"subject": [rng.choice(subjects) for _ in s.text],
                         "body": s.text, "is_spam": s.is_spam})


def counts(frame):
    """Context: links, money signs, exclamation marks and length."""
    rows = []
    for subject, body in zip(frame.subject, frame.body):
        t = f"{subject} {body}".lower()
        rows.append([min(len(re.findall(r"http|www\.", t)), 5) / 5,
                     min(len(re.findall(r"\$|£|₦|\bn\d", t)), 5) / 5,
                     min(t.count("!"), 5) / 5,
                     min(len(t), 3000) / 3000])
    return np.array(rows)


def build_email_model(use_context: bool = True) -> Pipeline:
    parts = [("body", TfidfVectorizer(ngram_range=(1, 2), min_df=3,
                                      max_features=30000, sublinear_tf=True),
              "body")]
    if use_context:
        parts += [("subject", TfidfVectorizer(min_df=2, max_features=5000),
                   "subject"),
                  ("counts", FunctionTransformer(counts), ["subject", "body"])]
    return Pipeline([("features", ColumnTransformer(parts)),
                     ("classifier", LogisticRegression(max_iter=2000, C=4))])


def train_email_model() -> Pipeline:
    full = pd.concat([load_email(), nigerian_email()], ignore_index=True)
    return build_email_model().fit(full, full.is_spam)


if __name__ == "__main__":
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from sklearn.model_selection import train_test_split

    from challenge import OK, SCAM

    tr, te = train_test_split(load_email(), test_size=0.25, random_state=1)
    ch = pd.DataFrame({"subject": "", "body": SCAM + OK})
    for name, ctx, aug in [("Body only", False, False),
                           ("With context", True, False),
                           ("Context + augmentation", True, True)]:
        train = pd.concat([tr, nigerian_email()]) if aug else tr
        m = build_email_model(ctx).fit(train, train.is_spam)
        pred, c = m.predict(te), m.predict(ch)
        tn, fp, fn, tp = confusion_matrix(te.is_spam, pred).ravel()
        print(f"{name}: accuracy {accuracy_score(te.is_spam, pred):.3f}, "
              f"F1 {f1_score(te.is_spam, pred):.3f}, wrongly flagged {fp}, "
              f"missed {fn} | Nigerian challenge: caught {c[:10].sum()}/10, "
              f"wrongly flagged {c[10:].sum()}/10")
