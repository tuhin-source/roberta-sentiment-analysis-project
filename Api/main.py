# from fastapi import FastAPI
# from pydantic import BaseModel
# from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification

# # -------- Request Model --------
# class SentimentRequest(BaseModel):
#     text: str

# # -------- FastAPI App --------
# app = FastAPI(
#     title="Local RoBERTa Sentiment API",
#     description="Sentiment Analysis using locally fine-tuned RoBERTa model",
#     version="1.0",
# )

# # -------- Label Mapping --------
# LABEL_MAP = {
#     "LABEL_0": "Negative",
#     "LABEL_1": "Neutral",
#     "LABEL_2": "Positive"
# }

# # -------- Load Local Model --------
# MODEL_DIR = "C:/Hugging_Face/1_Sentiment_Analysis_RoBerta/roberta-sentiment-finetuned-final"

# print("Loading model and tokenizer from:", MODEL_DIR)
# model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
# tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

# sentiment_pipeline = pipeline(
#     "text-classification",
#     model=model,
#     tokenizer=tokenizer
# )

# print("Model loaded successfully!")

# # -------- Routes --------
# @app.get("/")
# def root():
#     return {"message": "Local RoBERTa Sentiment API is running!"}

# @app.post("/predict")
# def predict_sentiment(request: SentimentRequest):
#     text = request.text.strip()

#     if not text:
#         return {"error": "Text cannot be empty"}

#     prediction = sentiment_pipeline(text)[0]

#     raw_label = prediction["label"]
#     friendly_label = LABEL_MAP.get(raw_label, raw_label)

#     return {
#         "input_text": text,
#         "label": friendly_label,      
#         "confidence": float(prediction["score"]),
#         "raw_label": raw_label        
#     }

from fastapi import FastAPI
from pydantic import BaseModel
from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
from transformers_interpret import SequenceClassificationExplainer

# -------- Request Model --------
class SentimentRequest(BaseModel):
    text: str

# -------- FastAPI App --------
app = FastAPI(
    title="RoBERTa Sentiment + Interpretability API",
    description="Sentiment classification + word-level explanations",
    version="1.0",
)

# -------- Label Mapping --------
LABEL_MAP = {
    "LABEL_0": "Negative",
    "LABEL_1": "Neutral",
    "LABEL_2": "Positive"
}

# -------- Load Model & Tokenizer --------
MODEL_DIR = "C:/Hugging_Face/1_Sentiment_Analysis_RoBerta/roberta-sentiment-finetuned-final"

print("Loading model with attention enabled...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_DIR,
    output_attentions=True
)
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

# Pipeline for predictions
sentiment_pipeline = pipeline(
    "text-classification",
    model=model,
    tokenizer=tokenizer
)

# Explainer for word attributions
cls_explainer = SequenceClassificationExplainer(model, tokenizer)

print("Model + Explainer Loaded Successfully!")

# -------- Routes --------
@app.get("/")
def root():
    return {"message": "RoBERTa Sentiment + Interpretation API is running!"}


# -------- Sentiment Prediction --------
@app.post("/predict")
def predict_sentiment(request: SentimentRequest):
    text = request.text.strip()
    if not text:
        return {"error": "Text cannot be empty"}

    prediction = sentiment_pipeline(text)[0]
    raw_label = prediction["label"]
    friendly_label = LABEL_MAP.get(raw_label, raw_label)

    return {
        "input_text": text,
        "label": friendly_label,
        "confidence": float(prediction["score"]),
        "raw_label": raw_label
    }


# -------- Explain Predictions --------
@app.post("/explain")
def explain_prediction(request: SentimentRequest):
    text = request.text.strip()
    if not text:
        return {"error": "Text cannot be empty"}

    # Generate word attributions
    attributions = cls_explainer(text)

    # Format output cleanly
    explanation = [
        {"token": token, "attribution_score": float(score)}
        for token, score in attributions
    ]

    return {
        "input_text": text,
        "explanations": explanation
    }

# from fastapi import FastAPI
# from pydantic import BaseModel
# from transformers import pipeline, AutoTokenizer, AutoModelForSequenceClassification
# from transformers_interpret import SequenceClassificationExplainer

# # -------- Request Model --------
# class SentimentRequest(BaseModel):
#     text: str

# # -------- FastAPI App --------
# app = FastAPI(
#     title="RoBERTa Sentiment + Interpretability API",
#     description="Sentiment classification + word-level explanations using HuggingFace model",
#     version="1.0",
# )

# # -------- Label Mapping --------
# LABEL_MAP = {
#     "LABEL_0": "Negative",
#     "LABEL_1": "Neutral",
#     "LABEL_2": "Positive"
# }

# # -------- Load Model From Hugging Face Hub --------
# MODEL_ID = "Tuhin20/roberta-sentiment-finetuned-final"

# print("Downloading model from Hugging Face Hub...")
# model = AutoModelForSequenceClassification.from_pretrained(
#     MODEL_ID,
#     output_attentions=True
# )
# tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

# # Pipeline for predictions
# sentiment_pipeline = pipeline(
#     "text-classification",
#     model=model,
#     tokenizer=tokenizer
# )

# # Explainer for word attributions
# cls_explainer = SequenceClassificationExplainer(model, tokenizer)

# print("Model + Explainer Loaded Successfully from HuggingFace!")

# # -------- Routes --------
# @app.get("/")
# def root():
#     return {"message": "RoBERTa Sentiment + Interpretation API (HuggingFace Version) is running!"}


# # -------- Sentiment Prediction --------
# @app.post("/predict")
# def predict_sentiment(request: SentimentRequest):
#     text = request.text.strip()
#     if not text:
#         return {"error": "Text cannot be empty"}

#     prediction = sentiment_pipeline(text)[0]
#     raw_label = prediction["label"]
#     friendly_label = LABEL_MAP.get(raw_label, raw_label)

#     return {
#         "input_text": text,
#         "label": friendly_label,
#         "confidence": float(prediction["score"]),
#         "raw_label": raw_label
#     }


# # -------- Explain Predictions --------
# @app.post("/explain")
# def explain_prediction(request: SentimentRequest):
#     text = request.text.strip()
#     if not text:
#         return {"error": "Text cannot be empty"}

#     # Word-level attributions
#     attributions = cls_explainer(text)

#     explanation = [
#         {"token": token, "attribution_score": float(score)}
#         for token, score in attributions
#     ]

#     return {
#         "input_text": text,
#         "explanations": explanation
#     }

