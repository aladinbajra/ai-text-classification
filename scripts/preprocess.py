#!/usr/bin/env python3
"""
Data preprocessing script for SMS Spam dataset.
"""

import pandas as pd
import numpy as np
import re
import string
from pathlib import Path

try:
    import nltk
    from nltk.corpus import stopwords
    # Install optional corpora explicitly; importing a module must work offline.
    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False

def load_sms_dataset(data_path="data/SMSSpamCollection"):
    """Load SMS Spam dataset from tab-separated file."""
    file_path = Path(data_path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    df = pd.read_csv(file_path, sep='\t', header=None, names=['label', 'text'], encoding='latin-1')
    return df

def preprocess_text(text):
    """Preprocess a single text string."""
    if pd.isna(text):
        return ""
    
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    if NLTK_AVAILABLE:
        try:
            stop_words = set(stopwords.words('english'))
            words = text.split()
            words = [word for word in words if word not in stop_words]
            text = ' '.join(words)
        except:
            pass
    
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def main():
    """Main function to preprocess SMS Spam dataset."""
    print("SMS Spam Dataset Preprocessing")
    print("=" * 50)
    
    try:
        print("Loading SMS Spam dataset...")
        df = load_sms_dataset()
        print(f"Dataset loaded successfully! Shape: {df.shape}")
        
        print("\nPreprocessing text data...")
        print("- Converting to lowercase")
        print("- Removing punctuation")
        if NLTK_AVAILABLE:
            print("- Removing stopwords")
        else:
            print("- Skipping stopwords (NLTK not available)")
        print("- Stripping extra spaces")
        
        df['clean_text'] = df['text'].apply(preprocess_text)
        
        print("\n" + "=" * 50)
        print("FIRST 5 ROWS - ORIGINAL vs CLEANED TEXT:")
        print("=" * 50)
        
        display_df = df[['text', 'clean_text']].head()
        for idx, row in display_df.iterrows():
            print(f"\nRow {idx + 1}:")
            print(f"Original:  {row['text']}")
            print(f"Cleaned:   {row['clean_text']}")
            print("-" * 80)
        
        print("\n" + "=" * 50)
        print("PREPROCESSING STATISTICS:")
        print("=" * 50)
        
        original_lengths = df['text'].str.len()
        cleaned_lengths = df['clean_text'].str.len()
        
        print(f"Average original text length: {original_lengths.mean():.1f} characters")
        print(f"Average cleaned text length: {cleaned_lengths.mean():.1f} characters")
        print(f"Average reduction: {((original_lengths - cleaned_lengths) / original_lengths * 100).mean():.1f}%")
        
        empty_after_cleaning = (df['clean_text'] == '').sum()
        print(f"Texts that became empty after cleaning: {empty_after_cleaning}")
        
        print("\n" + "=" * 50)
        print("PREPROCESSING COMPLETED SUCCESSFULLY!")
        print("=" * 50)
        print("The dataset now has a 'clean_text' column with preprocessed text.")
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please make sure the SMSSpamCollection file is in the data/ directory.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
