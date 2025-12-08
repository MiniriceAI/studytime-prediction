"""
Utility functions for loading saved models and preprocessors.
"""
import joblib
import os
import sys
import numpy as np
from typing import Dict, Any, Optional

# Handle imports for both module and script execution
try:
    from .config_loader import get_value
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.config_loader import get_value


def load_baseline_model(model_path: str = None):
    """
    Load the trained baseline model.
    
    Args:
        model_path: Path to saved model (if None, uses config)
    
    Returns:
        Loaded model
    """
    if model_path is None:
        model_path = get_value('model', 'model_path', 'models/baseline_model.pkl')
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    model = joblib.load(model_path)
    return model


def load_preprocessor(preprocessor_path: str = None):
    """
    Load the preprocessing pipeline.
    
    Args:
        preprocessor_path: Path to saved preprocessor (if None, uses config)
    
    Returns:
        Dictionary with preprocessor and metadata
    """
    if preprocessor_path is None:
        preprocessor_path = get_value('data', 'preprocessor_path', 'models/preprocessor.pkl')
    
    if not os.path.exists(preprocessor_path):
        raise FileNotFoundError(f"Preprocessor file not found: {preprocessor_path}")
    
    preprocessor_data = joblib.load(preprocessor_path)
    return preprocessor_data


def preprocess_single_sample(data: Dict[str, Any], preprocessor_data: Dict) -> np.ndarray:
    """
    Preprocess a single sample for prediction.
    
    Args:
        data: Dictionary with feature values
        preprocessor_data: Loaded preprocessor data
    
    Returns:
        Preprocessed feature array
    """
    import pandas as pd
    try:
        from .data_preprocessing import extract_text_features
    except ImportError:
        from src.data_preprocessing import extract_text_features
    
    # Extract enhanced features from tokens
    tokens = data.get('tokens', '')
    text_features = extract_text_features(tokens)
    
    # Create feature dictionary with all required features
    features = {
        'grade_level': data.get('grade_level'),
        'student_type': data.get('student_type') or 'unknown',
        'task_type': data.get('task_type'),
        'difficulty': data.get('difficulty'),
        'device_type': data.get('device_type'),
        'time_of_day': data.get('time_of_day'),
        'word_count': text_features['word_count'],
        'question_count': text_features['question_count'],
        'word_count_mentioned': text_features['word_count_mentioned'],
        'paragraph_count': text_features['paragraph_count'],
        'line_count': text_features['line_count'],
        'duration_minutes': text_features['duration_minutes'],
        'max_number': text_features['max_number']
    }
    
    # Convert to DataFrame (single row)
    df = pd.DataFrame([features])
    
    # Get preprocessor
    preprocessor = preprocessor_data['preprocessor']
    
    # Transform
    X_processed = preprocessor.transform(df)
    
    return X_processed


def predict_baseline(data: Dict[str, Any], 
                    model_path: str = None,
                    preprocessor_path: str = None) -> float:
    """
    Make a prediction using the baseline model.
    
    Args:
        data: Dictionary with feature values
        model_path: Path to saved model (if None, uses config)
        preprocessor_path: Path to saved preprocessor (if None, uses config)
    
    Returns:
        Predicted time in minutes
    """
    # Load model and preprocessor (will use config if paths are None)
    model = load_baseline_model(model_path)
    preprocessor_data = load_preprocessor(preprocessor_path)
    
    # Preprocess sample
    X = preprocess_single_sample(data, preprocessor_data)
    
    # Predict
    prediction = model.predict(X)[0]
    
    # Ensure non-negative prediction
    return max(0.0, prediction)


if __name__ == "__main__":
    # Example usage
    sample_data = {
        'student_id': 's001',
        'grade_level': 3,
        'student_type': 'fast',
        'task_type': 'math_mcq',
        'difficulty': 2,
        'tokens': 'Solve 12 multiple-choice math questions focusing on addition and subtraction.',
        'device_type': 'desktop',
        'time_of_day': 'morning'
    }
    
    try:
        prediction = predict_baseline(sample_data)
        print(f"Predicted time: {prediction:.2f} minutes")
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please train the baseline model first using train_baseline.py")

