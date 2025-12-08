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


def load_data(data_path):
    """Load the dataset from CSV file."""
    df = pd.read_csv(data_path)
    return df


def extract_token_count(text):
    """Extract token count from text description (word count)."""
    if pd.isna(text):
        return 0
    return len(str(text).split())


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
    
    # Extract token count from tokens column
    df['token_count'] = df['tokens'].apply(extract_token_count)
    
    # Handle missing student_type values
    if df['student_type'].isna().any():
        # Fill missing values with 'unknown'
        df['student_type'] = df['student_type'].fillna('unknown')
    
    # Separate features and target
    feature_cols = ['grade_level', 'student_type', 'task_type', 'difficulty', 
                    'device_type', 'time_of_day', 'token_count']
    X = df[feature_cols].copy()
    y = df['time_spent_minutes'].values
    
    # Define categorical and numerical features
    categorical_features = ['student_type', 'task_type', 'device_type', 'time_of_day']
    numerical_features = ['grade_level', 'difficulty', 'token_count']
    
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


def split_data(X, y, test_size=0.15, val_size=0.15, random_state=42):
    """
    Split data into train, validation, and test sets.
    
    Args:
        X: Feature matrix
        y: Target vector
        test_size: Proportion of test set
        val_size: Proportion of validation set (from remaining after test split)
        random_state: Random seed
    
    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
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
    data_path = 'data/time_dataset.csv'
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

