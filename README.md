# Naija Spam Filter (SMS and Email)

A context-aware spam filter for SMS and email, with a Nigerian focus. COS331 Artificial Intelligence project.

**Live app:** https://boluwatife-max-spam-filter-app-b9vlc0.streamlit.app/

## Run it
    pip install -r requirements.txt
    python train.py          # evaluate the models
    python email_model.py    # evaluate the email model
    streamlit run app.py     # open the app

The first run needs internet to download the dataset.

## SMS dataset
[ExAIS_SMS](https://github.com/AbayomiAlli/SMS-Spam-Dataset): 5,240 SMS messages from 20 users
in a Nigerian university community (Onashoga et al., 2015, *Information Security Journal:
A Global Perspective*, 24(4-6), 133-145). The repository has no licence file and contains
personal messages, so the data is downloaded at run time and not copied here.

We keep incoming messages only and remove near-duplicates, leaving 2,770 (1,281 spam).

## How it works
- **Text:** TF-IDF of words, word pairs and character groups (helps with odd spellings).
- **Context:** sender type (phone number, short code, name), time of day, and whether the
  user had texted that sender before.
- **Classifier:** logistic regression.

## Results
5-fold cross-validation, grouped by user, so each model is tested on people it never saw.

| Model | Accuracy | Precision | Recall | F1 | Wrongly flagged | Spam missed |
|---|---|---|---|---|---|---|
| Text only | 0.814 | 0.824 | 0.759 | 0.790 | 207 | 309 |
| Text + context | 0.858 | 0.845 | 0.848 | 0.846 | 199 | 195 |

## Data augmentation and the "suspicious" warning
Scams from ordinary phone numbers are rare in the dataset, so the first model let them through.
- `augment.py` generates made-up Nigerian scam and ordinary messages, used for training only.
- If the context model passes a message from a phone number but a words-only model flags it,
  the app shows **Suspicious** instead of "not spam".

On the 2,770 real messages (same user-grouped cross-validation):

| Truth | Not spam | Suspicious | Spam |
|---|---|---|---|
| Ordinary (1,489) | 1,248 | 32 | 209 |
| Spam (1,281) | 190 | 4 | 1,087 |

On 20 hand-written messages from phone numbers (`challenge.py`): 7 of 10 scams were marked spam
or suspicious, and 1 of 10 ordinary messages was marked suspicious. Before augmentation, 0 of 10
scams were caught. This small set also guided the design, so treat it as a demonstration, not an
unbiased test.

## Email filter
**Data:** [Enron-Spam](https://github.com/MWiechmann/enron_spam_data) (Metsis et al., 2006), public
English company email. It is **not African**. Made-up Nigerian examples are added for training.
We use a random sample of 12,000 unique emails so it fits free hosting.

**Model:** logistic regression on the body, the subject and counts of links, money signs,
exclamation marks and length. The sender's address is used only for warning signs, because
this dataset does not include it.

75/25 split of the sample. The challenge set is the 20 Nigerian messages, sent as email bodies.

| Model | Accuracy | F1 | Wrongly flagged | Missed | Scams caught | Ordinary flagged |
|---|---|---|---|---|---|---|
| Body only | 0.983 | 0.983 | 34 | 17 | 10/10 | 7/10 |
| With context | 0.983 | 0.984 | 30 | 20 | 9/10 | 5/10 |
| Context + augmentation | 0.985 | 0.985 | 26 | 20 | 9/10 | 3/10 |

High scores on Enron do not mean it will do as well on Nigerian email today.

## Explain why
`signs.py` lists warning signs (prize, OTP or BVN, urgency, payment, link, number to call) and
gives advice. These are simple hand-written rules shown beside the verdict, not the model's
internal reasoning.

## Limitations
- The sections above on features and results describe SMS; see Email filter for email.
- The data is old (mostly from 2013 to 2016), so newer scams may be missed.
- Labels often mark network-operator messages as spam, even ones a user might want.
  Sender type therefore carries a lot of weight: 75% of short-code messages are spam
  against 2% of those from phone numbers. Some scams from normal numbers still get through.
- Some numbers in the data are damaged (e.g. `2.35E+12`), which weakens the reply history.
- The augmented messages are template-based, not real.
