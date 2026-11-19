#!/usr/bin/env python3
"""
Prediction script for AI text classification.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
if __package__:
    from .preprocess import preprocess_text
else:
    from preprocess import preprocess_text

class TextClassifier:
    """Class for making predictions with trained text classification models."""
    
    def __init__(self, models_dir="models/"):
        """Initialize the classifier with models directory."""
        self.models_dir = Path(models_dir)
        self.model = None
        self.vectorizer = None
        
    def load_model(self, model_name="sms_spam_nb_model"):
        """Load trained model and vectorizer."""
        model_path = self.models_dir / f"{model_name}.pkl"
        vectorizer_path = self.models_dir / "tfidf_vectorizer.pkl"
        
        if not model_path.exists() or not vectorizer_path.exists():
            raise FileNotFoundError(f"Model files not found. Please train a model first.")
        
        self.model = joblib.load(model_path)
        self.vectorizer = joblib.load(vectorizer_path)
        
        print(f"Model loaded from: {model_path}")
        print(f"Vectorizer loaded from: {vectorizer_path}")
        
    def predict_single(self, text):
        """Predict class for a single text."""
        if self.model is None or self.vectorizer is None:
            raise ValueError("Model not loaded. Please load a model first.")
        
        processed_text = preprocess_text(text)
        X = self.vectorizer.transform([processed_text])
        prediction = self.model.predict(X)[0]
        probability = self.model.predict_proba(X)[0]
        
        return prediction, probability
    
    def predict_batch(self, texts):
        """Predict classes for multiple texts."""
        if self.model is None or self.vectorizer is None:
            raise ValueError("Model not loaded. Please load a model first.")
        
        processed_texts = [preprocess_text(text) for text in texts]
        X = self.vectorizer.transform(processed_texts)
        predictions = self.model.predict(X)
        probabilities = self.model.predict_proba(X)
        
        return predictions, probabilities
    
    def predict_from_file(self, input_file, output_file=None, text_column="text"):
        """Predict classes for texts in a CSV file."""
        input_path = Path(input_file)
        output_path = Path(output_file) if output_file is not None else input_path.with_name(f"{input_path.stem}_predictions.csv")
        if output_path.resolve() == input_path.resolve():
            raise ValueError("Prediction output must differ from the input file.")
        df = pd.read_csv(input_path)
        
        if text_column not in df.columns:
            raise ValueError(f"Column '{text_column}' not found in the input file.")
        
        predictions, probabilities = self.predict_batch(df[text_column].tolist())
        df['predicted_class'] = predictions
        df['prediction_confidence'] = np.max(probabilities, axis=1)
        
        df.to_csv(output_path, index=False)
        print(f"Predictions saved to: {output_path}")
        
        return df

if __name__ == "__main__":
    classifier = TextClassifier()
    print("TextClassifier initialized. Load a model to start making predictions.")
