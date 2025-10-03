#!/usr/bin/env python3
"""
SMS Spam Classification Model Training Script.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
from pathlib import Path

def load_sms_dataset(data_path="data/SMSSpamCollection"):
    """Load SMS Spam dataset from tab-separated file."""
    print("[INFO] Loading SMS Spam dataset...")
    file_path = Path(data_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    df = pd.read_csv(file_path, sep='\t', header=None, names=['label', 'text'], encoding='latin-1')
    print(f"[OK] Dataset loaded successfully! Shape: {df.shape}")
    return df

def check_for_clean_text(df):
    """Check if clean_text column exists, if not use text column."""
    if 'clean_text' in df.columns:
        print("[OK] Found 'clean_text' column - using preprocessed text")
        return 'clean_text'
    else:
        print("[WARNING] 'clean_text' column not found - using original 'text' column")
        return 'text'

def split_dataset(df, text_column, target_column='label', test_size=0.2):
    """Split dataset into training and test sets."""
    print(f"\n[INFO] Splitting dataset into {int((1-test_size)*100)}% train, {int(test_size*100)}% test...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        df[text_column], 
        df[target_column], 
        test_size=test_size, 
        random_state=42, 
        stratify=df[target_column]
    )
    
    print(f"[OK] Training set: {len(X_train)} samples")
    print(f"[OK] Test set: {len(X_test)} samples")
    
    return X_train, X_test, y_train, y_test

def vectorize_text(X_train, X_test):
    """Convert text to numerical features using TF-IDF."""
    print("\n[INFO] Converting text to numerical features using TF-IDF...")
    
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        stop_words='english',
        lowercase=True,
        strip_accents='unicode'
    )
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    print(f"[OK] Training features shape: {X_train_tfidf.shape}")
    print(f"[OK] Test features shape: {X_test_tfidf.shape}")
    print(f"[OK] Vocabulary size: {len(vectorizer.vocabulary_)}")
    
    return X_train_tfidf, X_test_tfidf, vectorizer

def train_classifier(X_train, y_train):
    """Train Multinomial Naive Bayes classifier."""
    print("\n[INFO] Training Multinomial Naive Bayes classifier...")
    
    model = MultinomialNB()
    model.fit(X_train, y_train)
    
    print("[OK] Model training completed!")
    return model

def evaluate_model(model, X_test, y_test):
    """Evaluate the trained model."""
    print("\n[INFO] Evaluating model performance...")
    
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"[OK] Model accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    print("\n[RESULTS] Classification Report:")
    print("=" * 60)
    print(classification_report(y_test, y_pred))
    
    print("\n[RESULTS] Confusion Matrix:")
    print("=" * 30)
    cm = confusion_matrix(y_test, y_pred)
    print(f"                 Predicted")
    print(f"Actual    Ham    Spam")
    print(f"Ham      {cm[0,0]:4d}   {cm[0,1]:4d}")
    print(f"Spam     {cm[1,0]:4d}   {cm[1,1]:4d}")
    
    return y_pred

def save_model_and_vectorizer(model, vectorizer, models_dir="models/"):
    """Save the trained model and vectorizer."""
    print(f"\n[INFO] Saving model and vectorizer to '{models_dir}' folder...")
    
    models_path = Path(models_dir)
    models_path.mkdir(exist_ok=True)
    
    model_path = models_path / "sms_spam_nb_model.pkl"
    vectorizer_path = models_path / "tfidf_vectorizer.pkl"
    joblib.dump(model, model_path)
    joblib.dump(vectorizer, vectorizer_path)
    
    print(f"[OK] Model saved to: {model_path}")
    print(f"[OK] Vectorizer saved to: {vectorizer_path}")

def main():
    """Main function to train SMS Spam classification model."""
    print("SMS Spam Classification Model Training")
    print("=" * 50)
    
    try:
        df = load_sms_dataset()
        text_column = check_for_clean_text(df)
        X_train, X_test, y_train, y_test = split_dataset(df, text_column)
        X_train_tfidf, X_test_tfidf, vectorizer = vectorize_text(X_train, X_test)
        model = train_classifier(X_train_tfidf, y_train)
        y_pred = evaluate_model(model, X_test_tfidf, y_test)
        save_model_and_vectorizer(model, vectorizer)
        
        print("\n" + "=" * 50)
        print("[SUCCESS] MODEL TRAINING COMPLETED SUCCESSFULLY!")
        print("=" * 50)
        print("The trained model and vectorizer are ready for making predictions.")
        print("Use predict.py to make predictions on new SMS messages.")
        
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        print("Please make sure the SMSSpamCollection file is in the data/ directory.")
    except Exception as e:
        print(f"[ERROR] An error occurred: {e}")

if __name__ == "__main__":
    main()
