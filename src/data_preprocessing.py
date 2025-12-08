"""
Data preprocessing and feature engineering for student assignment time prediction.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import joblib
import os

# Handle imports for both module and script execution
try:
    from .config_loader import get_config, get_value
except ImportError:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.config_loader import get_config, get_value


def load_data(data_path):
    """Load the dataset from CSV file."""
    df = pd.read_csv(data_path)
    return df


def extract_token_count(text):
    """Extract token count from text description (word count)."""
    if pd.isna(text):
        return 0
    return len(str(text).split())


def extract_text_features(text):
    """
    Extract multiple features from task description text.
    
    Args:
        text: Task description string
    
    Returns:
        Dictionary with extracted features:
        - word_count: Total word count
        - question_count: Number of questions mentioned
        - word_count_mentioned: Word count if mentioned (e.g., "380-word")
        - paragraph_count: Number of paragraphs mentioned
        - line_count: Number of lines mentioned (for coding)
        - duration_minutes: Duration in minutes if mentioned (e.g., "6-minute", "3 minute")
        - max_number: Largest number found in text (general complexity indicator)
    """
    import re
    
    if pd.isna(text):
        text = ""
    else:
        text = str(text).lower()
    
    features = {
        'word_count': len(text.split()),
        'question_count': 0,
        'word_count_mentioned': 0,
        'paragraph_count': 0,
        'line_count': 0,
        'duration_minutes': 0,
        'max_number': 0
    }
    
    # Extract all numbers from text
    numbers = re.findall(r'\d+', text)
    if numbers:
        numbers_int = [int(n) for n in numbers]
        features['max_number'] = max(numbers_int)
    
    # Extract question count patterns: "X questions", "X MCQs", "answer X questions"
    question_patterns = [
        r'(\d+)\s*(?:multiple-choice|mcq|mcqs|question)',
        r'answer\s+(\d+)\s+question',
        r'solve\s+(\d+)\s+(?:question|mcq)',
        r'complete\s+(\d+)\s+(?:question|mcq)'
    ]
    for pattern in question_patterns:
        matches = re.findall(pattern, text)
        if matches:
            features['question_count'] = max(features['question_count'], max([int(m) for m in matches]))
    
    # Extract word count: "X-word" or "X word"
    word_count_patterns = [
        r'(\d+)[-\s]word',
        r'(\d+)\s+word\s+story',
        r'(\d+)\s+word\s+passage'
    ]
    for pattern in word_count_patterns:
        matches = re.findall(pattern, text)
        if matches:
            features['word_count_mentioned'] = max(features['word_count_mentioned'], max([int(m) for m in matches]))
    
    # Extract paragraph count: "X-paragraph" or "X paragraph"
    paragraph_patterns = [
        r'(\d+)[-\s]paragraph',
        r'(\d+)\s+paragraph'
    ]
    for pattern in paragraph_patterns:
        matches = re.findall(pattern, text)
        if matches:
            features['paragraph_count'] = max(features['paragraph_count'], max([int(m) for m in matches]))
    
    # Extract line count: "X lines" or "X line"
    line_patterns = [
        r'(\d+)\s+line',
        r'across\s+(\d+)\s+line'
    ]
    for pattern in line_patterns:
        matches = re.findall(pattern, text)
        if matches:
            features['line_count'] = max(features['line_count'], max([int(m) for m in matches]))
    
    # Extract duration in minutes: "X-minute" or "X minute"
    duration_patterns = [
        r'(\d+)[-\s]minute',
        r'(\d+)\s+minute'
    ]
    for pattern in duration_patterns:
        matches = re.findall(pattern, text)
        if matches:
            features['duration_minutes'] = max(features['duration_minutes'], max([int(m) for m in matches]))
    
    return features


def preprocess_data(df, save_preprocessor=True, preprocessor_path='models/preprocessor.pkl'):
    """
    Preprocess the data with feature engineering.
    
    Args:
        df: Raw dataframe
        save_preprocessor: Whether to save the preprocessor pipeline
        preprocessor_path: Path to save the preprocessor
    
    Returns:
        X: Feature matrix
        y: Target vector
        preprocessor: Fitted preprocessor
    """
    # Create a copy to avoid modifying original
    df = df.copy()
    
    # Extract enhanced features from tokens column
    text_features = df['tokens'].apply(extract_text_features)
    text_features_df = pd.DataFrame(list(text_features))
    
    # Add extracted features to dataframe
    df = pd.concat([df, text_features_df], axis=1)
    
    # Handle missing student_type values
    if df['student_type'].isna().any():
        # Fill missing values with 'unknown'
        df['student_type'] = df['student_type'].fillna('unknown')
    
    # Separate features and target
    feature_cols = ['grade_level', 'student_type', 'task_type', 'difficulty', 
                    'device_type', 'time_of_day', 
                    'word_count', 'question_count', 'word_count_mentioned', 
                    'paragraph_count', 'line_count', 'duration_minutes', 'max_number']
    X = df[feature_cols].copy()
    y = df['time_spent_minutes'].values
    
    # Define categorical and numerical features
    categorical_features = ['student_type', 'task_type', 'device_type', 'time_of_day']
    numerical_features = ['grade_level', 'difficulty', 'word_count', 'question_count', 
                         'word_count_mentioned', 'paragraph_count', 'line_count', 
                         'duration_minutes', 'max_number']
    
    # Create preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), 
             categorical_features)
        ],
        remainder='passthrough'
    )
    
    # Fit and transform
    X_processed = preprocessor.fit_transform(X)
    
    # Get feature names for later use
    feature_names = numerical_features.copy()
    # Add one-hot encoded feature names
    for cat_feat in categorical_features:
        categories = X[cat_feat].unique()
        # Skip first category (drop='first')
        for cat in sorted(categories)[1:]:
            feature_names.append(f"{cat_feat}_{cat}")
    
    # Save preprocessor if requested
    if save_preprocessor:
        os.makedirs(os.path.dirname(preprocessor_path), exist_ok=True)
        joblib.dump({
            'preprocessor': preprocessor,
            'feature_names': feature_names,
            'categorical_features': categorical_features,
            'numerical_features': numerical_features
        }, preprocessor_path)
        print(f"Preprocessor saved to {preprocessor_path}")
    
    return X_processed, y, preprocessor, feature_names


def split_data(X, y, test_size=None, val_size=None, random_state=None):
    """
    Split data into train, validation, and test sets.
    
    Args:
        X: Feature matrix
        y: Target vector
        test_size: Proportion of test set (if None, uses config)
        val_size: Proportion of validation set (if None, uses config)
        random_state: Random seed (if None, uses config)
    
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    # Load from config if not provided
    if test_size is None:
        test_size = get_value('data', 'test_size', 0.15)
    if val_size is None:
        val_size = get_value('data', 'val_size', 0.15)
    if random_state is None:
        random_state = get_value('data', 'random_state', 42)
    # First split: train+val vs test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # Second split: train vs val
    val_size_adjusted = val_size / (1 - test_size)  # Adjust for remaining data
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size_adjusted, random_state=random_state
    )
    
    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Validation set: {X_val.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":
    # Example usage
    data_path = get_value('data', 'data_path', 'data/time_dataset.csv')
    df = load_data(data_path)
    print(f"Loaded {len(df)} samples")
    print(f"\nData shape: {df.shape}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    print(f"\nData types:\n{df.dtypes}")
    
    # Preprocess
    X, y, preprocessor, feature_names = preprocess_data(df)
    print(f"\nProcessed features shape: {X.shape}")
    print(f"Number of features: {len(feature_names)}")
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    
    # Save splits for later use
    np.savez('data/processed_data.npz',
             X_train=X_train, X_val=X_val, X_test=X_test,
             y_train=y_train, y_val=y_val, y_test=y_test)
    print("\nProcessed data saved to data/processed_data.npz")

