# Naija SMS Spam Filter

A context-aware spam filter for Nigerian SMS messages. COS331 Artificial Intelligence project.

**Live app:** https://boluwatife-max-spam-filter-app-b9vlc0.streamlit.app/

## Run it
    pip install -r requirements.txt
    python train.py          # evaluate the models
    streamlit run app.py     # open the app

The first run needs internet to download the dataset.

## Dataset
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

## Limitations
- SMS only, not email.
- The data is old (mostly from 2013 to 2016), so newer scams may be missed.
- Labels often mark network-operator messages as spam, even ones a user might want.
  Sender type therefore carries a lot of weight: 75% of short-code messages are spam
  against 2% of those from phone numbers. A scam sent from a normal number may slip through.
- Some numbers in the data are damaged (e.g. `2.35E+12`), which weakens the reply history.
- No data augmentation yet.
