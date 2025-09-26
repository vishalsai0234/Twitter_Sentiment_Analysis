import streamlit as st
import pickle
import numpy as np
from tensorflow.keras.models import load_model
import spacy

# Load vectorizer, labelencoder and model
with open("tfidf_vectorizer.pkl", "rb") as f:
    vec = pickle.load(f)
with open("labelencoder.pkl", "rb") as f:
    le = pickle.load(f)
model = load_model("sentiment_model_inference.h5")

nlp = spacy.load("en_core_web_sm")

def preprocess_text(txt):
    if not txt or not txt.strip():
        return ""
    doc = nlp(str(txt))
    filtered = [token.lemma_.lower() for token in doc if not token.is_stop and not token.is_punct]
    return ' '.join(filtered)

st.title("Twitter Sentiment Analysis App")
user_input = st.text_area("Enter text to analyze")

if st.button("Predict"):
    if not user_input.strip():
        st.warning("Please enter some text!")
    else:
        preprocessed_text = [preprocess_text(user_input)]
        vectorized_text = vec.transform(preprocessed_text)
        preds = model.predict(vectorized_text)
        pred_class_index = np.argmax(preds, axis=1)[0]
        predicted_label = le.inverse_transform([pred_class_index])[0]
        st.success(f"Predicted Sentiment: {predicted_label}")
        #st.write("Raw model output probabilities:", preds.tolist())
