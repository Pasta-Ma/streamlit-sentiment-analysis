
import streamlit as st
from transformers import pipeline

st.set_page_config(
    page_title="Sentiment Analysis",
    page_icon="💬",
    layout="centered"
)


st.title("Sentiment Analysis")
st.write("Enter some text below to analyse its sentiment.")

# Load  model
@st.cache_resource
def load_model():
    return pipeline(
        "sentiment-analysis",
        model="distilbert/distilbert-base-uncased-finetuned-sst-2-english"
    )

sentiment_model = load_model()

# input
user_text = st.text_area(
    "Enter your text:",
    placeholder="Write something here..."
)

# Analyse
if st.button("Analyse Sentiment"):
    if user_text.strip():
        with st.spinner("Analysing text..."):
            result = sentiment_model(user_text)[0]

        sentiment = result["label"]
        confidence = result["score"] * 100

        st.subheader("Analysis Result")

        if sentiment == "POSITIVE":
            st.success("Sentiment: Positive")
        else:
            st.error("Sentiment: Negative")

        st.metric("Confidence", f"{confidence:.2f}%")

        # Confidence visualization
        st.write("Confidence level:")
        st.progress(result["score"])

    else:
        st.warning("error.")
