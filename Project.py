# Required Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import tkinter as tk
from tkinter import filedialog

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

def select_file():
    """Open file dialog to select CSV file"""
    root = tk.Tk()
    root.withdraw()
    root.attributes('-topmost', True)
    
    file_path = filedialog.askopenfilename(
        title="Select CSV File",
        filetypes=[
            ("CSV files", "*.csv"),
            ("All files", "*.*")
        ]
    )
    
    root.destroy()
    return file_path

def load_dataset(file_path):
    """Load dataset from specified file path"""
    if not file_path:
        raise ValueError("No file selected")
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    print(f"Loading dataset from: {file_path}")
    
    try:
        df = pd.read_csv(file_path)
    except UnicodeDecodeError:
        df = pd.read_csv(file_path, encoding='latin-1')
    except Exception as e:
        print(f"Error loading file: {e}")
        raise
    
    return df

def preprocess_data(df):
    """Preprocess the dataset"""
    print("Preprocessing data...")
    
    # Drop non-numeric columns if they exist
    columns_to_drop = ['FileName', 'md5Hash']
    existing_columns_to_drop = [col for col in columns_to_drop if col in df.columns]
    if existing_columns_to_drop:
        df.drop(columns=existing_columns_to_drop, inplace=True)
    
    # Rename 'Benign' column to 'label' if it exists
    if 'Benign' in df.columns:
        df.rename(columns={'Benign': 'label'}, inplace=True)
    
    # Check for nulls
    null_counts = df.isnull().sum()
    if null_counts.any():
        print("Null values found, removing them...")
    
    # Drop rows with any missing values
    initial_rows = len(df)
    df.dropna(inplace=True)
    final_rows = len(df)
    
    if initial_rows != final_rows:
        print(f"Removed {initial_rows - final_rows} rows with missing values")
    
    print(f"Final dataset shape: {df.shape}")
    return df

def train_and_evaluate_model(X, y):
    """Train and evaluate the Random Forest model"""
    print("Training Random Forest model...")
    
    # Normalize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Testing set: {X_test.shape[0]} samples")
    
    # Train Random Forest Model
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    
    # Predict & Evaluate
    y_pred = rf_model.predict(X_test)
    
    return rf_model, scaler, X_test, y_test, y_pred

def plot_confusion_matrix(y_test, y_pred):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.show()

def main():
    try:
        print("Malware Detection System")
        print("Please select your dataset CSV file...")
        
        # Get file path using dialog
        file_path = select_file()
        
        if not file_path:
            print("No file selected. Exiting.")
            return
        
        print(f"Selected file: {os.path.basename(file_path)}")
        
        # Load dataset
        df = load_dataset(file_path)
        print(f"Dataset loaded with {len(df)} rows and {len(df.columns)} columns")
        
        # Preprocess data
        df = preprocess_data(df)
        
        # Features and target
        if 'label' not in df.columns:
            # Try to find alternative label columns
            possible_labels = ['Label', 'class', 'Class', 'target', 'Target', 'malware', 'Malware']
            for possible in possible_labels:
                if possible in df.columns:
                    df.rename(columns={possible: 'label'}, inplace=True)
                    print(f"Renamed '{possible}' column to 'label'")
                    break
            
            if 'label' not in df.columns:
                print("Available columns:", list(df.columns))
                raise ValueError("'label' column not found in dataset")
        
        X = df.drop('label', axis=1)
        y = df['label'].astype(int)
        
        print(f"Number of features: {X.shape[1]}")
        print(f"Target distribution:\n{y.value_counts()}")
        
        # Train and evaluate model
        model, scaler, X_test, y_test, y_pred = train_and_evaluate_model(X, y)
        
        # Display results
        print("\nModel Results:")
        accuracy = accuracy_score(y_test, y_pred)
        print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred))
        
        # Plot confusion matrix
        print("Plotting confusion matrix...")
        plot_confusion_matrix(y_test, y_pred)
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"\nTop 10 Most Important Features:")
        print(feature_importance.head(10).to_string(index=False))
        
        print("\nAnalysis complete!")
        
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()