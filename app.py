import pandas as pd
import streamlit as st

from core import build_model, load_data, sender_type, time_of_day

st.set_page_config(page_title="Naija SMS Spam Filter")


@st.cache_resource(show_spinner="Downloading data and training (first run only)")
def get_model():
    d = load_data()
    return build_model().fit(d, d.is_spam)


st.title("Naija SMS Spam Filter")
st.write("Checks a text message using its words **and** its context.")

model = get_model()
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
        p = model.predict_proba(row)[0, 1]
        if p >= 0.5:
            st.error(f"Likely SPAM (score {p:.0%})")
        else:
            st.success(f"Likely NOT spam (spam score {p:.0%})")
