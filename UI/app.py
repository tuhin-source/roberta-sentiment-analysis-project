import streamlit as st
import requests
import matplotlib.pyplot as plt

# -------------------------------
# CONFIG
# -------------------------------
FASTAPI_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="RoBERTa Sentiment Analysis",
    layout="wide",
    page_icon="🤖"
)

st.title("🤖 RoBERTa Sentiment Analysis + Explanation")
st.write("Enter text below to get sentiment prediction and explanation.")

# -------------------------------
# TEXT INPUT
# -------------------------------
user_text = st.text_area(
    "Enter your text:",
    height=150,
    placeholder="Type something like: This app is awesome!"
)

col1, col2 = st.columns(2)
predict_btn = col1.button("🔮 Predict Sentiment")
explain_btn = col2.button("🧠 Explain Prediction")

# -------------------------------
# FUNCTIONS
# -------------------------------
def get_prediction(text):
    response = requests.post(f"{FASTAPI_URL}/predict", json={"text": text})
    return response.json()

def get_explanation(text):
    response = requests.post(f"{FASTAPI_URL}/explain", json={"text": text})
    return response.json()

# -------------------------------
# PREDICTION
# -------------------------------
if predict_btn and user_text.strip():
    with st.spinner("Analyzing sentiment..."):
        result = get_prediction(user_text)

    st.subheader("🔮 Sentiment Result")
    st.write(f"**Label:** {result['label']}")
    st.write(f"**Confidence:** {round(result['confidence'], 4)}")

# -------------------------------
# EXPLANATION
# -------------------------------
if explain_btn and user_text.strip():
    with st.spinner("Generating explanation..."):
        result = get_explanation(user_text)

    st.subheader("🧠 Explanation (Word Attributions)")

    tokens = result["explanations"]

    # Display raw table
    st.write("Raw attributions:")
    st.dataframe(tokens)

    # ----------------------------------------
    # Matplotlib Attribution Bar Chart
    # ----------------------------------------
    tokens_clean = []
    scores_clean = []

    for item in tokens:
        t = item["token"]
        s = item["attribution_score"]
        if t not in {"<s>", "</s>", ""}:
            tokens_clean.append(t)
            scores_clean.append(s)

    fig, ax = plt.subplots(figsize=(8, 3))
    colors = ["green" if s >= 0 else "red" for s in scores_clean]

    ax.bar(tokens_clean, scores_clean, color=colors)
    ax.set_title("Word Importance for Sentiment Prediction", fontsize=12)
    ax.set_xlabel("Words")
    ax.set_ylabel("Importance Score")
    plt.xticks(rotation=45)
    plt.tight_layout()

    st.pyplot(fig)
