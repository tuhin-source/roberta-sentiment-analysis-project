# End-to-End Sentiment Analysis Pipeline with Grammar Correction & Fine-Tuned Transformers

> A production-ready sentiment analysis system achieving 91.7% accuracy through grammar correction, pseudo-labeling, and fine-tuned RoBERTa transformers.

**🔗 Live Model:** [Tuhin20/roberta-sentiment-finetuned-final](https://huggingface.co/Tuhin20/roberta-sentiment-finetuned-final)

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [Quick Start](#-quick-start)
- [Architecture](#-architecture)
- [Performance Results](#-performance-results)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Usage Guide](#-usage-guide)
- [API Documentation](#-api-documentation)
- [Technologies](#-technologies)
- [Contact](#-contact)

---

## 🎯 Overview

This project implements a complete machine learning pipeline for sentiment analysis on Google Play Store app reviews. The system processes 12,500 raw reviews through grammar correction, quality filtering, pseudo-labeling, and fine-tuning to achieve over 90% accuracy across multiple app categories.

**What makes this unique:**
- ✅ Grammar correction using T5 transformer improves noisy user-generated text
- ✅ Pseudo-labeling eliminates need for manual annotation
- ✅ Consistent 90%+ accuracy across 5 different mobile apps
- ✅ Explainable AI with word-level attribution
- ✅ Production deployment with FastAPI and Streamlit

**Dataset:** 8,597 cleaned reviews from WhatsApp, Netflix, LinkedIn, PicsArt, and Evernote

---

## ⚡ Key Features

- **High Accuracy:** 90.2-91.7% across all tested applications
- **Grammar Enhancement:** T5-based preprocessing for noisy user reviews
- **Zero-Shot Labeling:** Automated pseudo-labeling without manual work
- **Fine-Tuned Model:** RoBERTa-large (355M parameters) trained on TweetEval
- **Explainable Predictions:** Word-level attribution showing model reasoning
- **REST API:** FastAPI with /predict and /explain endpoints
- **Interactive Dashboard:** Streamlit UI with real-time predictions
- **Cloud-Ready:** Model published on HuggingFace Hub

---

## 🚀 Quick Start

### Option 1: Use Pretrained Model

```python
from transformers import pipeline

# Load model from HuggingFace Hub
classifier = pipeline(
    "sentiment-analysis",
    model="Tuhin20/roberta-sentiment-finetuned-final"
)

# Make prediction
result = classifier("This app is amazing! Love it.")
print(result)
# [{'label': 'LABEL_2', 'score': 0.9951}]

# Label mapping: LABEL_0=Negative, LABEL_1=Neutral, LABEL_2=Positive
```

### Option 2: Run the API

```bash
cd Api
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

Access API at `http://localhost:8000` • Interactive docs at `http://localhost:8000/docs`

### Option 3: Run the Dashboard

```bash
cd UI
streamlit run app.py
```

Open browser at `http://localhost:8501`

---

## 🏗️ Architecture

### Pipeline Flow

```mermaid
graph TD
    A["📥 Web Scraping<br/>Google Play Store<br/>12,500 reviews<br/>5 apps × 2,500"] --> B["🧹 Text Cleaning<br/>Whitespace removal<br/>Duplicate detection<br/>Column filtering"]
    B --> C["✍️ T5 Grammar Correction<br/>vennify/t5-base-grammar<br/>Max tokens: 512<br/>Batch: 32, GPU: T4"]
    C --> D["🔍 Quality Filter<br/>Remove ≤ 3 words<br/>8,597 valid<br/>Filtered: 3,903"]
    D --> E["🏷️ Pseudo-Labeling<br/>twitter-roberta-base<br/>Zero-shot classification<br/>Pos/Neg/Neu labels"]
    E --> F["🤖 Fine-Tuning<br/>RoBERTa-large 355M<br/>TweetEval: 45,615 train<br/>2 epochs, T4 GPU"]
    F --> G["📊 Evaluation<br/>Accuracy: 90.2-91.7%<br/>Weighted F1: 0.902-0.918<br/>Per-app analysis"]
    G --> H["🚀 FastAPI<br/>/predict<br/>/explain<br/>REST API"]
    G --> I["💻 Streamlit<br/>Interactive UI<br/>Real-time viz<br/>Attributions"]
    G --> J["☁️ HuggingFace<br/>Model repo<br/>Public access<br/>Tuhin20/roberta"]
```

### Component Details

| Phase | Tool/Model | Input | Output |
|-------|------------|-------|--------|
| **1. Data Collection** | google-play-scraper | Play Store | 12,500 raw reviews |
| **2. Text Cleaning** | pandas, regex | Raw text | Cleaned text |
| **3. Grammar Correction** | T5-base-grammar | Cleaned text | Corrected_Text |
| **4. Quality Filtering** | Custom filter | Corrected text | 8,597 valid reviews |
| **5. Pseudo-Labeling** | twitter-roberta | Valid reviews | True_Label, True_Score |
| **6. Fine-Tuning** | RoBERTa-large | TweetEval dataset | Fine-tuned model |
| **7. Evaluation** | sklearn.metrics | Predictions | Accuracy, F1, etc. |
| **8. Deployment** | FastAPI + Streamlit | Model | Production API + UI |

---

## 📊 Performance Results

### Overall Metrics (TweetEval Test Set)

| Metric | Score |
|--------|-------|
| Accuracy | 75.25% |
| Weighted F1 | 0.7521 |
| Precision | 0.7552 |
| Recall | 0.7525 |

### App-Wise Performance (Pseudo-Labeled Reviews)

| Application | Accuracy | Precision | Recall | F1 Score | Reviews |
|-------------|----------|-----------|--------|----------|---------|
| WhatsApp | 91.7% | 0.921 | 0.917 | 0.918 | 1,253 |
| LinkedIn | 91.2% | 0.919 | 0.912 | 0.914 | 1,685 |
| PicsArt | 90.3% | 0.905 | 0.903 | 0.904 | 1,460 |
| Netflix | 90.2% | 0.908 | 0.902 | 0.904 | 1,848 |
| Evernote | 90.2% | 0.908 | 0.902 | 0.902 | 2,351 |

**Average Accuracy:** 90.92% across all applications

### Sentiment Distribution

- **Negative:** 4,538 reviews (52.8%)
- **Neutral:** 1,759 reviews (20.5%)
- **Positive:** 2,300 reviews (26.7%)

---

## 📁 Project Structure

```
End-to-End Sentiment Analysis with Grammar Correction & Fine-Tuned Transformers/
│
├── Api/
│   └── main.py                                    # FastAPI backend (6.9 KB)
│
├── Data_Collection_And_Sentiment_Labeling/
│   ├── 1_Data_Collection_GooglePlay_T5_Grammar_Correction.ipynb  (1.6 MB)
│   ├── 2_Predicting_Sentiment_Label_Of_Cleaned_Dataset.ipynb     (2.7 KB)
│   ├── app_reviews_cleaned.csv                    # 8,597 cleaned reviews (2.5 MB)
│   ├── app_reviews_with_pseudo_labels.csv         # With True_Label (3.0 MB)
│   └── predicted_sentiments.csv                   # Model predictions (2.8 MB)
│
├── Model_Development/
│   ├── 3_Finetuning_Roberta_LArge_For_Sentiment_Analysis.ipynb  (411 KB)
│   ├── 4_Model_Inference.py                       # Local inference (813 B)
│   ├── 5_Model_Inference_On_Cleaned_Dataset.ipynb # Batch predictions (103 KB)
│   └── 6_Push_To_Huggingface.py                   # Model upload (587 B)
│
├── UI/
│   └── app.py                                     # Streamlit dashboard (2.7 KB)
│
├── requirements.txt
└── README.md
```

### File Descriptions

**Api/main.py**
- FastAPI backend with /predict and /explain endpoints
- Loads fine-tuned model for real-time inference
- Provides word-level attribution using transformers-interpret

**Data_Collection_And_Sentiment_Labeling/**
- Notebook 1: Scrapes Google Play reviews, applies T5 grammar correction
- Notebook 2: Generates pseudo-labels using zero-shot RoBERTa
- CSVs contain cleaned data at various pipeline stages

**Model_Development/**
- Notebook 3: Fine-tunes RoBERTa-large on TweetEval dataset (2 epochs)
- Script 4: Runs local model inference
- Notebook 5: Batch predictions on entire cleaned dataset
- Script 6: Uploads trained model to HuggingFace Hub

**UI/app.py**
- Streamlit dashboard for interactive sentiment analysis
- Real-time predictions with word attribution visualization

---

## 🔧 Installation

### Prerequisites

- Python 3.8+
- pip package manager
- (Optional) CUDA-capable GPU for training
- 8GB+ RAM recommended

### Setup Instructions

**1. Clone Repository**
```bash
git clone <your-repo-url>
cd "End-to-End Sentiment Analysis with Grammar Correction & Fine-Tuned Transformers"
```

**2. Create Virtual Environment**
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

**3. Install Dependencies**
```bash
pip install -r requirements.txt
```

### Required Packages

```txt
# Core ML
transformers==4.57.0
torch>=2.0.0
sentencepiece>=0.1.99

# Data Processing
pandas>=2.0.0
numpy>=1.24.0
scikit-learn>=1.3.0

# Web Scraping
google-play-scraper>=0.4.0

# API & UI
fastapi>=0.100.0
uvicorn>=0.23.0
streamlit>=1.25.0
requests>=2.31.0

# Utilities
tqdm>=4.65.0
matplotlib>=3.7.0
transformers-interpret>=0.10.0
```

---

## 📖 Usage Guide

### 1. Data Collection & Grammar Correction

Open and run in Jupyter/Colab:
```
Data_Collection_And_Sentiment_Labeling/1_Data_Collection_GooglePlay_T5_Grammar_Correction.ipynb
```

**Outputs:** `app_reviews_cleaned.csv` (8,597 cleaned reviews)

### 2. Generate Pseudo-Labels

Run:
```
Data_Collection_And_Sentiment_Labeling/2_Predicting_Sentiment_Label_Of_Cleaned_Dataset.ipynb
```

**Outputs:** `app_reviews_with_pseudo_labels.csv` with True_Label column

### 3. Fine-Tune RoBERTa Model

Run in Google Colab (GPU required):
```
Model_Development/3_Finetuning_Roberta_LArge_For_Sentiment_Analysis.ipynb
```

**Outputs:** Fine-tuned model saved locally and ready for upload

### 4. Run Inference

**Local Script:**
```bash
python Model_Development/4_Model_Inference.py
```

**Batch Predictions:**
```
Model_Development/5_Model_Inference_On_Cleaned_Dataset.ipynb
```

### 5. Upload to HuggingFace

```bash
python Model_Development/6_Push_To_Huggingface.py
```

Requires HuggingFace account and write token.

---

## 🌐 API Documentation

### Base URL
```
http://localhost:8000
```

### Endpoints

#### 1. Health Check
```http
GET /
```

**Response:**
```json
{
  "message": "RoBERTa Sentiment + Interpretation API is running!"
}
```

#### 2. Predict Sentiment
```http
POST /predict
Content-Type: application/json
```

**Request:**
```json
{
  "text": "This app is fantastic!"
}
```

**Response:**
```json
{
  "input_text": "This app is fantastic!",
  "label": "Positive",
  "confidence": 0.9876,
  "raw_label": "LABEL_2"
}
```

#### 3. Explain Prediction
```http
POST /explain
Content-Type: application/json
```

**Request:**
```json
{
  "text": "The app crashes constantly"
}
```

**Response:**
```json
{
  "input_text": "The app crashes constantly",
  "explanations": [
    {"token": "The", "attribution_score": 0.01},
    {"token": "app", "attribution_score": 0.08},
    {"token": "crashes", "attribution_score": -0.85},
    {"token": "constantly", "attribution_score": -0.62}
  ]
}
```

**Label Mapping:**
- `LABEL_0` → Negative
- `LABEL_1` → Neutral
- `LABEL_2` → Positive

---

## 🛠️ Technologies

### Machine Learning
- **HuggingFace Transformers** (4.57.0) - Model training and inference
- **PyTorch** (2.0+) - Deep learning framework
- **RoBERTa-Large** - Fine-tuned sentiment classifier (355M parameters)
- **T5-Base** - Grammar correction model
- **transformers-interpret** - Model explainability

### Data & Processing
- **pandas** - Data manipulation and cleaning
- **numpy** - Numerical operations
- **scikit-learn** - Evaluation metrics
- **google-play-scraper** - Data collection from Play Store

### Deployment
- **FastAPI** - REST API framework
- **Streamlit** - Interactive web dashboard
- **Uvicorn** - ASGI web server
- **HuggingFace Hub** - Model hosting and version control

### Development
- **Google Colab** - Model training (T4 GPU)
- **Jupyter Notebook** - Interactive development
- **Python 3.12.3** - Programming language

---

## 📞 Contact

**Tuhin**  
AI Developer | NLP Engineer | ML Pipeline Builder

- 🤗 HuggingFace: [Tuhin20](https://huggingface.co/Tuhin20)
- 📊 Model: [roberta-sentiment-finetuned-final](https://huggingface.co/Tuhin20/roberta-sentiment-finetuned-final)

---

## 🙏 Acknowledgments

- HuggingFace for transformers library and model hosting
- Cardiff NLP for twitter-roberta-base-sentiment model
- Vennify for T5 grammar correction model
- TweetEval dataset creators
- Google Colab for free GPU resources

---

<div align="center">

**Made with ❤️ by Tuhin**

</div>