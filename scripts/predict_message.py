#!/usr/bin/env python3
"""
SMS Spam Prediction Script.
"""

import pandas as pd
import numpy as np
import re
import string
import joblib
from pathlib import Path

try:
    import nltk
    from nltk.corpus import stopwords
    # Install optional corpora explicitly; importing a module must work offline.
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

class SMSSpamPredictor:
    """SMS Spam prediction class."""
    
    def __init__(self, models_dir="models/"):
        """Initialize the predictor with models directory."""
        self.models_dir = Path(models_dir)
        self.model = None
        self.vectorizer = None
        self.stop_words = set()
        
        if NLTK_AVAILABLE:
            try:
                self.stop_words = set(stopwords.words('english'))
            except:
                pass
    
    def load_model_and_vectorizer(self):
        """Load the trained model and TF-IDF vectorizer."""
        print("[INFO] Loading trained model and vectorizer...")
        
        model_path = self.models_dir / "sms_spam_nb_model.pkl"
        vectorizer_path = self.models_dir / "tfidf_vectorizer.pkl"
        
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        if not vectorizer_path.exists():
            raise FileNotFoundError(f"Vectorizer file not found: {vectorizer_path}")
        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)
        
        print(f"[OK] Model loaded from: {model_path}")
        print(f"[OK] Vectorizer loaded from: {vectorizer_path}")
        print("[OK] Ready to make predictions!")
    
    def preprocess_text(self, text):
        """Preprocess text the same way as training data."""
        if pd.isna(text) or text == "":
            return ""
        
        text = str(text).lower()
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        if self.stop_words:
            try:
                words = text.split()
                words = [word for word in words if word not in self.stop_words]
                text = ' '.join(words)
            except:
                pass
        
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def predict_category(self, message):
        """Predict the category of a given message."""
        if self.model is None or self.vectorizer is None:
            raise ValueError("Model not loaded. Please load the model first.")
        
        processed_message = self.preprocess_text(message)
        
        if processed_message == "":
            return "ham", 0.0, "Empty message after preprocessing"
        
        message_tfidf = self.vectorizer.transform([processed_message])
        prediction = self.model.predict(message_tfidf)[0]
        probabilities = self.model.predict_proba(message_tfidf)[0]
        confidence = max(probabilities)
        
        return prediction, confidence, processed_message
    
    def explain_prediction(self, prediction, confidence):
        """Explain the prediction to the user."""
        if prediction == "spam":
            explanation = f"This message appears to be SPAM (confidence: {confidence:.2%}). "
            explanation += "It may contain promotional content, suspicious links, or other characteristics typical of spam messages."
        else:
            explanation = f"This message appears to be HAM (legitimate) (confidence: {confidence:.2%}). "
            explanation += "It looks like a normal, personal message."
        
        return explanation

def main():
    """Main function for interactive SMS spam prediction."""
    print("SMS Spam Prediction System")
    print("=" * 40)
    
    try:
        predictor = SMSSpamPredictor()
        predictor.load_model_and_vectorizer()
        
        print("\n" + "=" * 40)
        print("INTERACTIVE PREDICTION MODE")
        print("=" * 40)
        print("Enter SMS messages to classify as HAM (legitimate) or SPAM")
        print("Type 'exit' to quit the program")
        print("-" * 40)
        
        while True:
            message = input("\nEnter your SMS message: ").strip()
            
            if message.lower() in ['exit', 'quit', 'q']:
                print("\n[INFO] Thank you for using SMS Spam Prediction System!")
                print("Goodbye!")
                break
            
            if not message:
                print("[WARNING] Please enter a message or type 'exit' to quit.")
                continue
            
            try:
                prediction, confidence, processed_text = predictor.predict_category(message)
                
                print(f"\n[RESULTS]")
                print(f"Original message: {message}")
                print(f"Processed text: {processed_text}")
                print(f"Predicted category: {prediction.upper()}")
                print(f"Confidence: {confidence:.2%}")
                
                explanation = predictor.explain_prediction(prediction, confidence)
                print(f"Explanation: {explanation}")
                
                if prediction == "spam":
                    print("🚨 SPAM DETECTED!")
                else:
                    print("✅ Legitimate message")
                
            except Exception as e:
                print(f"[ERROR] Prediction failed: {e}")
                print("Please try again with a different message.")
    
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        print("Please make sure you have trained the model first by running:")
        print("python scripts/train_model.py")
    except Exception as e:
        print(f"[ERROR] An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()

