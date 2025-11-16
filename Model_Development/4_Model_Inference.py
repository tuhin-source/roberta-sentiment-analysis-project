from transformers import pipeline, AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = "C:/Hugging_Face/1_Sentiment_Analysis_RoBerta/roberta-sentiment-finetuned-final"

# 1. Manually load the model using the Auto classes
# This is more robust than relying solely on the pipeline for loading local paths
print("Loading model and tokenizer...")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

# 2. Pass the loaded objects to the pipeline
sentiment_pipeline = pipeline(
    "text-classification",
    model=model,        # Pass the loaded model object
    tokenizer=tokenizer # Pass the loaded tokenizer object
)

# Test
preds = sentiment_pipeline(["This app is awesome!", "Terrible experience."])
print(preds)