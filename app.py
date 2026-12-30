import pandas as pd
import streamlit as st

from core import load_data, sender_type, time_of_day, train_models, verdicts
from email_model import train_email_model
from signs import ADVICE, sender_signs, warning_signs

st.set_page_config(page_title="Naija Spam Filter")


@st.cache_resource(show_spinner="Training the SMS model (first run only)")
def get_sms_models():
    return train_models(load_data())


@st.cache_resource(show_spinner="Training the email model (first run only)")
def get_email_model():
    return train_email_model()


def explain(signs, risky):
    if signs:
        st.subheader("Why be careful" if risky else "Things to notice anyway")
        for s in signs:
            st.write(f"- {s}")
    elif risky:
        st.write("No simple warning sign found. The model judged it from "
                 "patterns in the wording and context.")
    if risky:
        st.info(f"**What to do:** {ADVICE}")


st.title("Naija Spam Filter")
st.write("Checks SMS and email using the words **and** the context, "
         "and tells you what to watch for.")
sms_tab, email_tab = st.tabs(["SMS", "Email"])

with sms_tab:
    text = st.text_area("Message")
    sender = st.text_input("Sender (number, short code or name)",
                           placeholder="e.g. 08012345678, 131 or MTN")
    hour = st.slider("Hour received (24h)", 0, 23, 12)
    replied = st.checkbox("I have texted this sender before")
    if st.button("Check message"):
        if not text.strip() or not sender.strip():
            st.warning("Enter both the message and the sender.")
        else:
            row = pd.DataFrame([{
                "text": text,
                "sender_type": sender_type(sender),
                "time_of_day": time_of_day(hour),
                "replied_before": "yes" if replied else "no",
            }])
            verdict, p = verdicts(get_sms_models(), row)[0]
            if verdict == "spam":
                st.error(f"Likely SPAM (score {p:.0%})")
            elif verdict == "suspicious":
                st.warning("SUSPICIOUS: it came from a normal number, but the "
                           "words look like spam.")
            else:
                st.success(f"Likely NOT spam (spam score {p:.0%})")
            signs = warning_signs(text)
            if signs and not replied and sender_type(sender) == "phone":
                signs.append("Comes from a number you haven't texted")
            explain(signs, verdict != "ok")

with email_tab:
    address = st.text_input("Sender's email address")
    subject = st.text_input("Subject")
    body = st.text_area("Email body")
    if st.button("Check email"):
        if not (subject + body).strip():
            st.warning("Enter a subject or a body.")
        else:
            row = pd.DataFrame([{"subject": subject, "body": body[:3000]}])
            p = get_email_model().predict_proba(row)[0, 1]
            if p >= 0.5:
                st.error(f"Likely SPAM (score {p:.0%})")
            else:
                st.success(f"Likely NOT spam (spam score {p:.0%})")
            content = f"{subject} {body}"
            signs = warning_signs(content) + sender_signs(address, content)
            explain(signs, p >= 0.5)
