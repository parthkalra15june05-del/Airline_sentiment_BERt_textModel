# app.py
import streamlit as st
import torch
import joblib
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import numpy as np
import pandas as pd
import torch.nn.functional as F
import plotly.express as px


# ── Load model, tokenizer, and label encoder ─────────────
@st.cache_resource
def load_model():
    model = AutoModelForSequenceClassification.from_pretrained("./sentiment_model")
    tokenizer = AutoTokenizer.from_pretrained("./sentiment_model")
    label_encoder = joblib.load("./sentiment_model/label_encoder.pkl")
    return model, tokenizer, label_encoder


model, tokenizer, label_encoder = load_model()
model.eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)

# ── Dashboard title ─────────────────────────────────────
st.set_page_config(page_title="Airline Sentiment Dashboard", layout="wide")
st.title("✈️ Airline Sentiment Analysis (BERT-based)")
st.write("Predict the sentiment of a tweet: negative, neutral, or positive.")

# ── Tabs for input types ───────────────────────────────
tab_manual, tab_csv = st.tabs(["Manual Text", "Upload CSV"])

# ── Manual Text Prediction ─────────────────────────────
with tab_manual:
    user_text = st.text_area("Enter your tweet here:")
    if st.button("Predict", key="manual"):
        if not user_text.strip():
            st.warning("Please enter some text!")
        else:
            with st.spinner("Predicting..."):
                tokens = tokenizer(user_text, padding="max_length", truncation=True,
                                   max_length=128, return_tensors="pt")
                tokens = {k: v.to(device) for k, v in tokens.items()}
                with torch.no_grad():
                    logits = model(**tokens).logits
                    probs = F.softmax(logits, dim=-1).cpu().numpy()[0]
                    pred_idx = np.argmax(probs)
                    pred_class = label_encoder.inverse_transform([pred_idx])[0]

            # Display result
            st.success(f"Predicted Sentiment: **{pred_class.upper()}**")
            st.subheader("Prediction Probabilities")
            prob_df = pd.DataFrame({
                "Class": label_encoder.classes_,
                "Probability": probs
            })
            st.dataframe(prob_df.style.format({"Probability": "{:.3f}"}))

            # Bar chart
            fig = px.bar(prob_df, x="Class", y="Probability", text="Probability", color="Class",
                         color_discrete_map={"negative": "red", "neutral": "gray", "positive": "green"})
            st.plotly_chart(fig, use_container_width=True)

# ── CSV Prediction ─────────────────────────────────────
with tab_csv:
    uploaded_file = st.file_uploader("Upload CSV with a 'text' column", type="csv")
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        if "text" not in df.columns:
            st.error("CSV must have a 'text' column!")
        else:
            if st.button("Predict CSV", key="csv"):
                with st.spinner("Predicting for CSV..."):
                    texts = df["text"].tolist()
                    batch_tokens = tokenizer(texts, padding=True, truncation=True,
                                             max_length=128, return_tensors="pt")
                    batch_tokens = {k: v.to(device) for k, v in batch_tokens.items()}
                    with torch.no_grad():
                        logits = model(**batch_tokens).logits
                        probs = F.softmax(logits, dim=-1).cpu().numpy()
                        preds = np.argmax(probs, axis=1)
                        classes = label_encoder.inverse_transform(preds)

                    df["predicted_sentiment"] = classes
                    st.success("✅ Predictions complete!")

                    # Display first 10 rows
                    st.dataframe(df.head(10))

                    # Class distribution chart
                    class_counts = df["predicted_sentiment"].value_counts().reset_index()
                    class_counts.columns = ["Class", "Count"]
                    fig2 = px.pie(class_counts, names="Class", values="Count", color="Class",
                                  color_discrete_map={"negative": "red", "neutral": "gray", "positive": "green"},
                                  title="Prediction Distribution")
                    st.plotly_chart(fig2, use_container_width=True)

                    # Download CSV
                    csv = df.to_csv(index=False).encode("utf-8")
                    st.download_button("Download Predictions CSV", data=csv, file_name="predictions.csv")