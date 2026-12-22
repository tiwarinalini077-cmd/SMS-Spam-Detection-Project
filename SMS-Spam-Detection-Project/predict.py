import joblib

model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

messages = [
    "Congratulations! You have won a free prize. Call now!",
    "Hey, are we still meeting for lunch today?"
]

for message in messages:
    message_tfidf = vectorizer.transform([message.lower().strip()])
    prediction = model.predict(message_tfidf)[0]
    print("\\nMessage:", message)
    print("Prediction:", "SPAM" if prediction == "spam" else "NOT SPAM")
