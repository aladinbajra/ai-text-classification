#!/usr/bin/env python3
"""
Bonus Features Script for SMS Spam Classification.
"""

import pandas as pd
import numpy as np
import re
import string
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns

try:
    import nltk
    from nltk.corpus import stopwords
    # Install optional corpora explicitly; importing a module must work offline.
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

try:
    from flask import Flask, request, jsonify
    FLASK_AVAILABLE = True
except ImportError:
    FLASK_AVAILABLE = False

class ModelComparison:
    """Class for comparing different ML models."""
    
    def __init__(self):
        """Initialize the model comparison class."""
        self.stop_words = set()
        self.vectorizer = None
        self.models = {}
        self.results = {}
        
        if NLTK_AVAILABLE:
            try:
                self.stop_words = set(stopwords.words('english'))
            except:
                pass
    
    def load_and_preprocess_data(self, data_path="data/SMSSpamCollection"):
        """Load and preprocess the SMS Spam dataset."""
        print("[INFO] Loading and preprocessing SMS Spam dataset...")
        
        file_path = Path(data_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        df = pd.read_csv(file_path, sep='\t', header=None, names=['label', 'text'], encoding='latin-1')
        print(f"[OK] Dataset loaded! Shape: {df.shape}")
        
        if 'clean_text' in df.columns:
            print("[OK] Using preprocessed 'clean_text' column")
            text_column = 'clean_text'
        else:
            print("[INFO] Preprocessing text data...")
            df['clean_text'] = df['text'].apply(self.preprocess_text)
            text_column = 'clean_text'
        
        return df, text_column
    
    def preprocess_text(self, text):
        """Preprocess text for model training."""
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
    
    def prepare_features(self, df, text_column):
        """Convert text to TF-IDF features."""
        print("[INFO] Converting text to TF-IDF features...")
        
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words='english',
            lowercase=True,
            strip_accents='unicode'
        )
        
        X = self.vectorizer.fit_transform(df[text_column])
        y = df['label']
        
        print(f"[OK] Features shape: {X.shape}")
        print(f"[OK] Vocabulary size: {len(self.vectorizer.vocabulary_)}")
        
        return X, y
    
    def train_models(self, X_train, y_train):
        """Train multiple models."""
        print("\n[INFO] Training models...")
        
        self.models = {
            'Multinomial Naive Bayes': MultinomialNB(),
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000)
        }
        
        for name, model in self.models.items():
            print(f"[INFO] Training {name}...")
            model.fit(X_train, y_train)
            print(f"[OK] {name} training completed!")
    
    def evaluate_models(self, X_test, y_test):
        """Evaluate all trained models."""
        print("\n[INFO] Evaluating models...")
        
        self.results = {}
        
        for name, model in self.models.items():
            print(f"\n[RESULTS] {name} Performance:")
            print("=" * 50)
            
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            precision = classification_report(y_test, y_pred, output_dict=True)
            
            self.results[name] = {
                'accuracy': accuracy,
                'precision': precision,
                'predictions': y_pred,
                'model': model
            }
            
            # Print detailed results
            print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
            print(f"Precision (Ham): {precision['ham']['precision']:.4f}")
            print(f"Precision (Spam): {precision['spam']['precision']:.4f}")
            print(f"Recall (Ham): {precision['ham']['recall']:.4f}")
            print(f"Recall (Spam): {precision['spam']['recall']:.4f}")
            print(f"F1-Score (Ham): {precision['ham']['f1-score']:.4f}")
            print(f"F1-Score (Spam): {precision['spam']['f1-score']:.4f}")
            
            print("\nDetailed Classification Report:")
            print(classification_report(y_test, y_pred))
    
    def plot_confusion_matrices(self, y_test):
        """Plot beautiful confusion matrices for all models."""
        print("\n[INFO] Creating confusion matrix plots...")
        
        plt.style.use('seaborn-v0_8-whitegrid')
        
        fig, axes = plt.subplots(1, len(self.models), figsize=(16, 7))
        if len(self.models) == 1:
            axes = [axes]
        
        colors = ['#2E8B57', '#DC143C']
        
        for i, (name, result) in enumerate(self.results.items()):
            cm = confusion_matrix(y_test, result['predictions'])
            cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
            
            sns.heatmap(cm, annot=True, fmt='d', 
                       cmap='YlOrRd', 
                       xticklabels=['Ham', 'Spam'], 
                       yticklabels=['Ham', 'Spam'],
                       ax=axes[i],
                       cbar_kws={'shrink': 0.8},
                       linewidths=2,
                       linecolor='white',
                       annot_kws={'fontsize': 14, 'fontweight': 'bold'})
            
            for j in range(cm.shape[0]):
                for k in range(cm.shape[1]):
                    text = axes[i].text(k + 0.5, j + 0.7, f'({cm_percent[j, k]:.1f}%)',
                                      ha="center", va="center", color="black", 
                                      fontsize=10, fontweight='bold')
            
            axes[i].set_title(f'{name}\nAccuracy: {result["accuracy"]:.3f} ({result["accuracy"]*100:.1f}%)', 
                            fontsize=14, fontweight='bold', pad=20)
            axes[i].set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
            axes[i].set_ylabel('True Label', fontsize=12, fontweight='bold')
            axes[i].tick_params(axis='x', labelsize=11)
            axes[i].tick_params(axis='y', labelsize=11)
        fig.suptitle('Model Comparison - Confusion Matrices', fontsize=18, fontweight='bold', y=0.98)
        
        plt.tight_layout()
        plt.savefig('model_comparison_confusion_matrices.png', dpi=300, bbox_inches='tight', facecolor='white')
        print("[OK] Confusion matrices saved as 'model_comparison_confusion_matrices.png'")
        plt.close()
    
    def compare_models(self):
        """Compare models and determine the best performer."""
        print("\n" + "=" * 60)
        print("MODEL COMPARISON SUMMARY")
        print("=" * 60)
        
        sorted_models = sorted(self.results.items(), 
                             key=lambda x: x[1]['accuracy'], 
                             reverse=True)
        
        print(f"{'Model':<25} {'Accuracy':<10} {'Ham F1':<10} {'Spam F1':<10}")
        print("-" * 60)
        
        for name, result in sorted_models:
            ham_f1 = result['precision']['ham']['f1-score']
            spam_f1 = result['precision']['spam']['f1-score']
            print(f"{name:<25} {result['accuracy']:<10.4f} {ham_f1:<10.4f} {spam_f1:<10.4f}")
        
        best_model_name, best_result = sorted_models[0]
        print(f"\n[WINNER] {best_model_name} performs best with {best_result['accuracy']:.4f} accuracy!")
        
        return best_model_name, best_result

class FlaskAPI:
    """Flask API for SMS spam prediction."""
    
    def __init__(self, model, vectorizer):
        """Initialize Flask API with trained model."""
        self.model = model
        self.vectorizer = vectorizer
        self.app = Flask(__name__)
        self.setup_routes()
    
    def setup_routes(self):
        """Setup API routes."""

    
        @self.app.route('/predict', methods=['POST'])
        def predict():
            """Predict SMS spam category."""
            try:
                data = request.get_json()
                
                if not data or 'message' not in data:
                    return jsonify({'error': 'Please provide a message in JSON format'}), 400
                
                message = data['message']
                
                processed_message = self.preprocess_message(message)
                
                if processed_message == "":
                    return jsonify({
                        'prediction': 'ham',
                        'confidence': 0.0,
                        'message': 'Empty message after preprocessing'
                    })
                
                message_tfidf = self.vectorizer.transform([processed_message])
                prediction = self.model.predict(message_tfidf)[0]
                confidence = max(self.model.predict_proba(message_tfidf)[0])
                
                return jsonify({
                    'prediction': prediction,
                    'confidence': float(confidence),
                    'processed_message': processed_message
                })
                
            except Exception as e:
                return jsonify({'error': str(e)}), 500
        
        @self.app.route('/health', methods=['GET'])
        def health():
            """Health check endpoint."""
            return jsonify({'status': 'healthy', 'model': 'SMS Spam Classifier'})
    
    def preprocess_message(self, text):
        """Preprocess message for prediction."""
        if not text:
            return ""
        
        text = str(text).lower()
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        try:
            from nltk.corpus import stopwords
            stop_words = set(stopwords.words('english'))
            words = text.split()
            words = [word for word in words if word not in stop_words]
            text = ' '.join(words)
        except:
            pass
        
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def run(self, host='127.0.0.1', port=5000, debug=False):
        """Run the Flask API."""
        print(f"\n[INFO] Starting Flask API on http://{host}:{port}")
        print("[INFO] Available endpoints:")
        print(f"  POST http://{host}:{port}/predict - Predict SMS spam")
        print(f"  GET  http://{host}:{port}/health - Health check")
        print("\n[INFO] Example usage:")
        print('curl -X POST http://127.0.0.1:5000/predict \\')
        print('  -H "Content-Type: application/json" \\')
        print('  -d \'{"message": "Free entry in 2 a wkly comp to win FA Cup final tkts"}\'')
        print("\n[INFO] Press Ctrl+C to stop the server")
        
        self.app.run(host=host, port=port, debug=debug)

def main():
    """Main function for model comparison and API."""
    print("SMS Spam Classification - Bonus Features")
    print("=" * 50)
    
    try:
        comparison = ModelComparison()
        df, text_column = comparison.load_and_preprocess_data()
        X, y = comparison.prepare_features(df, text_column)
        
        print("\n[INFO] Splitting data into train/test sets...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"[OK] Training set: {X_train.shape[0]} samples")
        print(f"[OK] Test set: {X_test.shape[0]} samples")
        
        comparison.train_models(X_train, y_train)
        comparison.evaluate_models(X_test, y_test)
        comparison.plot_confusion_matrices(y_test)
        best_model_name, best_result = comparison.compare_models()
        
        print(f"\n[INFO] Saving best model ({best_model_name})...")
        models_dir = Path("models")
        models_dir.mkdir(exist_ok=True)
        
        best_model = best_result['model']
        joblib.dump(best_model, models_dir / "best_model.pkl")
        joblib.dump(comparison.vectorizer, models_dir / "best_vectorizer.pkl")
        joblib.dump(best_model, models_dir / "sms_spam_nb_model.pkl")
        joblib.dump(comparison.vectorizer, models_dir / "tfidf_vectorizer.pkl")
        print("[OK] Best model saved with both naming conventions!")
        if FLASK_AVAILABLE:
            print("\n" + "=" * 50)
            print("STARTING FLASK API")
            print("=" * 50)
            
            api = FlaskAPI(best_model, comparison.vectorizer)
            api.run(debug=False)
        else:
            print("\n[INFO] Flask not available. Install with: pip install flask")
            print("[INFO] Model comparison completed successfully!")
    
    except FileNotFoundError as e:
        print(f"[ERROR] {e}")
        print("Please make sure the SMSSpamCollection file is in the data/ directory.")
    except Exception as e:
        print(f"[ERROR] An unexpected error occurred: {e}")

if __name__ == "__main__":
    main()

