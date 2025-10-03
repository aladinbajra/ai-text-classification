# SMS Spam Classification

A machine learning project that automatically classifies SMS messages as spam or legitimate (ham) using text analysis. The system achieves high accuracy and provides both command-line and web API interfaces for real-time spam detection.

## Features

- **Text Classification**: Automatically detects spam vs legitimate SMS messages
- **Multiple Models**: Compares Naive Bayes and Logistic Regression performance
- **Interactive Prediction**: Command-line interface for testing messages
- **Web API**: Flask-based REST API for integration
- **Visualizations**: Confusion matrices and performance charts
- **High Accuracy**: 97%+ classification accuracy

## Project Structure

```
ai-text-classification/
├── data/
│   └── SMSSpamCollection          # SMS dataset
├── models/                         # Trained models
│   ├── sms_spam_nb_model.pkl
│   ├── tfidf_vectorizer.pkl
│   ├── best_model.pkl
│   └── best_vectorizer.pkl
├── scripts/                        # Python scripts
│   ├── load_inspect.py            # Data inspection
│   ├── preprocess.py              # Text preprocessing
│   ├── train_model.py             # Model training
│   ├── predict_message.py         # Interactive prediction
│   ├── predict.py                 # Batch prediction
│   └── bonus_features.py          # Model comparison & API
├── requirements.txt               # Dependencies
└── README.md                      # This file
```

## Installation

**Requirements:** Python 3.8+

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Download NLTK data (optional):
   ```bash
   python -c "import nltk; nltk.download('stopwords')"
   ```

## Quick Start

1. **Inspect the dataset:**
   ```bash
   python scripts/load_inspect.py
   ```

2. **Train the model:**
   ```bash
   python scripts/train_model.py
   ```

3. **Test predictions:**
   ```bash
   python scripts/predict_message.py
   ```

4. **Compare models & start API:**
   ```bash
   python scripts/bonus_features.py
   ```

## Dataset

- **Name**: SMS Spam Collection Dataset
- **Source**: [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/SMS+Spam+Collection)
- **Size**: 5,572 SMS messages
- **Classes**: Ham (4,827) and Spam (745)

## Model Performance

| Metric | Naive Bayes | Logistic Regression |
|--------|-------------|-------------------|
| **Accuracy** | 97.13% | 95.96% |
| **Precision (Ham)** | 96.79% | 95.55% |
| **Precision (Spam)** | 100% | 100% |
| **Recall (Ham)** | 100% | 100% |
| **Recall (Spam)** | 78.52% | 69.80% |
| **F1-Score (Ham)** | 98.37% | 97.72% |
| **F1-Score (Spam)** | 87.97% | 82.21% |

## Bonus Features

- **Web API**: RESTful endpoints at `http://127.0.0.1:5000`
  - `GET /health` - API health check
  - `POST /predict` - SMS classification
- **Visualizations**: Beautiful confusion matrices and class distribution charts
- **Model Comparison**: Side-by-side performance analysis

## Troubleshooting

**NLTK Error:**
```bash
pip install nltk
python -c "import nltk; nltk.download('stopwords')"
```

**Missing Model Files:**
```bash
python scripts/train_model.py
```

**Missing Dependencies:**
```bash
pip install -r requirements.txt
```

## API Usage

**Health Check:**
```bash
curl http://127.0.0.1:5000/health
```

**SMS Prediction:**
```bash
curl -X POST http://127.0.0.1:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"message": "Free money! Click here!"}'
```

---

*A comprehensive machine learning project demonstrating text classification with high accuracy and multiple deployment options.*