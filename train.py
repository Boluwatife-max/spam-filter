"""Compare the text-only and context-aware models. Run: python train.py"""
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import GroupKFold, cross_val_predict

from core import build_model, load_data

d = load_data()
print(f"{len(d)} unique incoming messages, {d.is_spam.sum()} spam\n")
# Each user's messages are tested by a model that never saw that user
cv = GroupKFold(n_splits=5)
for name, ctx in [("Text only", False), ("Text + context", True)]:
    pred = cross_val_predict(build_model(ctx), d, d.is_spam, cv=cv,
                             groups=d.user)
    p, r, f, _ = precision_recall_fscore_support(d.is_spam, pred,
                                                 average="binary")
    tn, fp, fn, tp = confusion_matrix(d.is_spam, pred).ravel()
    print(f"{name}: accuracy {accuracy_score(d.is_spam, pred):.3f}, "
          f"precision {p:.3f}, recall {r:.3f}, F1 {f:.3f}")
    print(f"  real messages wrongly flagged: {fp}, spam missed: {fn}\n")

print("Spam share by sender type:")
print(d.groupby("sender_type").is_spam.agg(["count", "mean"]).round(2))

# ---- Augmentation and the "suspicious" warning ----
import pandas as pd
from challenge import OK, SCAM
from core import train_models, verdicts

got = pd.Series("", index=d.index)
for train_i, test_i in cv.split(d, d.is_spam, d.user):  # test on real data only
    models = train_models(d.iloc[train_i])
    got.iloc[test_i] = [v for v, _ in verdicts(models, d.iloc[test_i])]

print("\nFinal system, real messages (rows: truth, 1 = spam):")
print(pd.crosstab(d.is_spam, got))

challenge = pd.DataFrame(
    [{"text": x, "sender_type": "phone", "time_of_day": "afternoon",
      "replied_before": "no"} for x in SCAM + OK])
res = [v for v, _ in verdicts(train_models(d), challenge)]
for name, part in [("scams", res[:len(SCAM)]), ("ordinary", res[len(SCAM):])]:
    print(f"Challenge {name}: " + ", ".join(
        f"{k} {part.count(k)}" for k in ["spam", "suspicious", "ok"]))
