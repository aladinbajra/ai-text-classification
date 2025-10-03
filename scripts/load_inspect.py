#!/usr/bin/env python3
"""
Data loading and inspection utilities for SMS Spam dataset.
"""

import pandas as pd
import numpy as np
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

class DataLoader:
    """Class for loading and inspecting text classification datasets."""
    
    def __init__(self, data_path="data/"):
        """Initialize the DataLoader with data directory path."""
        self.data_path = Path(data_path)
        
    def load_sms_spam_dataset(self, filename="SMSSpamCollection"):
        """Load SMS Spam dataset from tab-separated file."""
        file_path = self.data_path / filename
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        df = pd.read_csv(file_path, sep='\t', header=None, names=['label', 'text'], encoding='latin-1')
        return df
    
    def inspect_data(self, df):
        """Inspect dataset basic information."""
        print("Dataset Shape:", df.shape)
        print("\nColumn Names:", df.columns.tolist())
        print("\nData Types:")
        print(df.dtypes)
        print("\nMissing Values:")
        print(df.isnull().sum())
        print("\nFirst 5 rows:")
        print(df.head())
        
    def plot_class_distribution(self, df, target_column):
        """Plot class distribution with beautiful styling."""
        if not MATPLOTLIB_AVAILABLE:
            print("Cannot create bar chart: matplotlib is not installed.")
            print("Install with: pip install matplotlib seaborn")
            return
            
        plt.style.use('seaborn-v0_8-whitegrid')
        
        counts = df[target_column].value_counts()
        total = counts.sum()
        percentages = (counts / total * 100).round(1)
        colors = ['#2E8B57', '#DC143C']
        try:
            fig, ax = plt.subplots(figsize=(12, 8))
            
            # Create beautiful bar plot
            bars = ax.bar(counts.index, counts.values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
            
            # Add value labels on top of bars
            for i, (bar, count, pct) in enumerate(zip(bars, counts.values, percentages.values)):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                       f'{count:,}\n({pct}%)', ha='center', va='bottom', 
                       fontsize=12, fontweight='bold', color='darkblue')
            
            # Styling
            ax.set_title('SMS Dataset Class Distribution', fontsize=18, fontweight='bold', pad=20)
            ax.set_xlabel('Message Type', fontsize=14, fontweight='bold')
            ax.set_ylabel('Number of Messages', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            ax.set_facecolor('#f8f9fa')
            
            # Customize ticks
            ax.tick_params(axis='x', labelsize=12)
            ax.tick_params(axis='y', labelsize=11)
            
            # Add total count annotation
            ax.text(0.5, 0.95, f'Total Messages: {total:,}', transform=ax.transAxes,
                   ha='center', va='top', fontsize=14, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.7))
            
            plt.tight_layout()
            plt.savefig('class_distribution.png', dpi=300, bbox_inches='tight', facecolor='white')
            plt.show()
            print("Beautiful bar chart saved and displayed successfully!")
        except Exception as e:
            import matplotlib
            matplotlib.use('Agg')
            fig, ax = plt.subplots(figsize=(12, 8))
            
            bars = ax.bar(counts.index, counts.values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
            
            for i, (bar, count, pct) in enumerate(zip(bars, counts.values, percentages.values)):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50,
                       f'{count:,}\n({pct}%)', ha='center', va='bottom', 
                       fontsize=12, fontweight='bold', color='darkblue')
            
            ax.set_title('SMS Dataset Class Distribution', fontsize=18, fontweight='bold', pad=20)
            ax.set_xlabel('Message Type', fontsize=14, fontweight='bold')
            ax.set_ylabel('Number of Messages', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            ax.set_facecolor('#f8f9fa')
            ax.tick_params(axis='x', labelsize=12)
            ax.tick_params(axis='y', labelsize=11)
            
            ax.text(0.5, 0.95, f'Total Messages: {total:,}', transform=ax.transAxes,
                   ha='center', va='top', fontsize=14, fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.7))
            
            plt.tight_layout()
            plt.savefig('class_distribution.png', dpi=300, bbox_inches='tight', facecolor='white')
            print("Bar chart saved as 'class_distribution.png'")
            plt.close()

def main():
    """Main function to load and inspect SMS Spam dataset."""
    loader = DataLoader()
    
    try:
        print("Loading SMS Spam dataset...")
        df = loader.load_sms_spam_dataset()
        
        print("\n" + "="*50)
        print("FIRST 5 ROWS OF THE DATASET:")
        print("="*50)
        print(df.head())
        
        print("\n" + "="*50)
        print("MESSAGES PER LABEL:")
        print("="*50)
        label_counts = df['label'].value_counts()
        print(f"Ham: {label_counts.get('ham', 0)} messages")
        print(f"Spam: {label_counts.get('spam', 0)} messages")
        print(f"Total: {len(df)} messages")
        
        print("\n" + "="*50)
        print("CREATING BAR CHART...")
        print("="*50)
        loader.plot_class_distribution(df, 'label')
        
        print("\n" + "="*50)
        print("DATASET SUMMARY:")
        print("="*50)
        loader.inspect_data(df)
        
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please make sure the SMSSpamCollection file is in the data/ directory.")
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
