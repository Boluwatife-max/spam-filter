"""Data loading, context features and model for the Nigerian SMS spam filter."""
import csv
import io
import re
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ExAIS_SMS, pinned to one commit so results can be reproduced
DATA_URL = ("https://raw.githubusercontent.com/AbayomiAlli/SMS-Spam-Dataset/"
            "228408132fe5ab4edd884e8111c693bc1eabe385/ExAIS_SMS%20Spam%20Dataset.zip")
ZIP_PATH = Path(__file__).parent / "data" / "exais.zip"
CONTEXT = ["sender_type", "time_of_day", "replied_before"]


def sender_type(sender: str) -> str:
    """phone = ordinary number, shortcode = e.g. 131, name = e.g. MTN."""
    s = str(sender).strip()
    if re.search(r"[A-DF-Za-df-z]", s):
        return "name"
    if len(re.sub(r"\D", "", s)) >= 10:
        return "phone"
    return "shortcode"


def time_of_day(hour: int) -> str:
    if 5 <= hour < 12:
        return "morning"
    if 12 <= hour < 17:
        return "afternoon"
    if 17 <= hour < 22:
        return "evening"
    return "night"


def download() -> Path:
    if not ZIP_PATH.exists():
        ZIP_PATH.parent.mkdir(exist_ok=True)
        with urllib.request.urlopen(DATA_URL, timeout=60) as r:
            ZIP_PATH.write_bytes(r.read())
    return ZIP_PATH


def load_data() -> pd.DataFrame:
    """Incoming messages only, with context features, duplicates removed."""
    rows = []
    with zipfile.ZipFile(download()) as z:
        for name in sorted(n for n in z.namelist() if n.endswith(".csv")):
            raw = z.read(name).decode("utf-8", "replace")
            for r in csv.reader(io.StringIO(raw, newline="")):
                if len(r) < 8:
                    continue
                # Unquoted commas split some messages over several columns
                text = ",".join(r[7:]).rstrip(",").strip()
                rows.append((name, r[1], r[2].strip(), r[4], r[6].strip(), text))
    d = pd.DataFrame(rows, columns=["user", "direction", "sender", "date",
                                    "label", "text"])
    d["date"] = pd.to_datetime(d["date"], format="%d/%m/%Y %H:%M",
                               errors="coerce")

    # Context: had this user already sent a message to this sender?
    first_sent = d[d.direction == "send"].groupby(["user", "sender"]).date.min()
    d = d[(d.direction == "receive") & (d.text != "")
          & d.label.isin(["HAM", "SPAM"])].copy()
    d["replied_before"] = [
        "yes" if (u, s) in first_sent.index and first_sent[(u, s)] < t else "no"
        for u, s, t in zip(d.user, d.sender, d.date)]
    d["sender_type"] = d.sender.map(sender_type)
    d["time_of_day"] = [time_of_day(t.hour) if pd.notna(t) else "unknown"
                        for t in d.date]
    d["is_spam"] = (d.label == "SPAM").astype(int)

    # Near-identical texts (differing only in numbers) would leak into testing
    key = d.text.str.lower().str.replace(r"\d+", "0", regex=True)
    return d[~key.duplicated()].reset_index(drop=True)


def build_model(use_context: bool = True) -> Pipeline:
    parts = [
        ("words", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                  sublinear_tf=True), "text"),
        ("chars", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5),
                                  min_df=3, sublinear_tf=True), "text"),
    ]
    if use_context:
        parts.append(("context", OneHotEncoder(handle_unknown="ignore"),
                      CONTEXT))
    return Pipeline([
        ("features", ColumnTransformer(parts)),
        ("classifier", LogisticRegression(max_iter=3000, C=4,
                                          class_weight="balanced")),
    ])


def train_models(data: pd.DataFrame):
    """Main (context) model and a words-only model, both with augmentation."""
    from augment import synthetic
    full = pd.concat([data, synthetic(20)], ignore_index=True)
    return (build_model(True).fit(full, full.is_spam),
            build_model(False).fit(full, full.is_spam))


def verdicts(models, rows: pd.DataFrame):
    """Return (verdict, spam score) per row: spam, suspicious or ok.

    "suspicious": the context model trusts an ordinary phone number, but the
    words alone look like spam.
    """
    main, words = (m.predict_proba(rows)[:, 1] for m in models)
    out = []
    for m, w, kind in zip(main, words, rows.sender_type):
        if m >= 0.5:
            out.append(("spam", m))
        elif kind == "phone" and w >= 0.5:
            out.append(("suspicious", w))
        else:
            out.append(("ok", m))
    return out
