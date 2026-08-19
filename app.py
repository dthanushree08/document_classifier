"""
app.py
------
This is the small website (web app) that lets anyone type in a document
and instantly see which category the trained model thinks it belongs to.

We use Streamlit because it turns a plain Python script into a website
without needing to write HTML or JavaScript by hand.
"""

import streamlit as st
import joblib
import os

st.set_page_config(page_title="Document Classifier", page_icon="📄")

st.title("📄 Document Classifier")
st.write(
    "Type or paste a short piece of text below. The model will guess "
    "which category it belongs to: Business, Sports, Technology, or Health."
)

MODEL_PATH = os.path.join("model", "classifier.pkl")
VECTORIZER_PATH = os.path.join("model", "vectorizer.pkl")


@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


if not os.path.exists(MODEL_PATH):
    st.error("No trained model found. Please run `python train_model.py` first.")
else:
    model, vectorizer = load_model()

    user_text = st.text_area(
        "Your document text",
        placeholder="Example: The company reported record profits this quarter.",
        height=150,
    )

    if st.button("Classify"):
        if user_text.strip() == "":
            st.warning("Please type something first.")
        else:
            vector = vectorizer.transform([user_text])
            prediction = model.predict(vector)[0]
            probabilities = model.predict_proba(vector)[0]

            st.success(f"Predicted category: **{prediction}**")

            st.write("Confidence breakdown:")
            for category, prob in sorted(
                zip(model.classes_, probabilities), key=lambda x: -x[1]
            ):
                st.write(f"{category}: {prob * 100:.1f}%")
                st.progress(float(prob))

st.markdown("---")
st.caption("Built with scikit-learn (TF-IDF + Naive Bayes) and Streamlit.")
