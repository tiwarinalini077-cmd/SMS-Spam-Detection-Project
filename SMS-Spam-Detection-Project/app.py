import streamlit as st
import joblib

@st.cache_resource
def load_artifacts():
    model = joblib.load("spam_model.pkl")
    vectorizer = joblib.load("tfidf_vectorizer.pkl")
    return model, vectorizer

st.set_page_config(page_title=" AI SMS Spam Detector", page_icon="📩")
st.title("📩 AI-Based SMS Spam Detection")
st.write("Enter a text message below to check whether it is spam or not.")

try:
    model, vectorizer = load_artifacts()
except FileNotFoundError:
    st.error("Model files not found. Run `python train_model.py` first.")
    st.stop()

message = st.text_area("Enter your SMS message:")
if st.button("Check Message"):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        message_tfidf = vectorizer.transform([message.lower().strip()])
        prediction = model.predict(message_tfidf)[0]
        if prediction == "spam":
            st.error("⚠️ This message may be SPAM.")
        else:
            st.success("✅ This message appears to be NOT SPAM (HAM).")

st.caption("Educational prototype trained on the UCI SMS Spam Collection dataset. Predictions may be incorrect.")
