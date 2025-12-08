"""
Evaluate LLM-based model on validation/test set.

Note: This script evaluates the LLM model performance, but does NOT train it.
The LLM (GPT) is already pre-trained and we only use it via API calls with prompts.
The dataset is used solely for evaluation purposes.
"""
import pandas as pd
import numpy as np
import sys
import os
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
import joblib

# Handle imports for both module and script execution
try:
    from .llm_predictor import LLMPredictor
    from .data_preprocessing import load_data
except ImportError:
    # If relative import fails, try absolute import (when running as script)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.llm_predictor import LLMPredictor
    from src.data_preprocessing import load_data


def evaluate_llm_model(data_path=None, save_results=False):
    """
    Evaluate LLM model on validation and test sets.
    
    Note: The LLM model is not trained on this data. It's a pre-trained model
    (GPT) that we call via API. This function only evaluates its performance
    on the provided dataset.
    
    Args:
        data_path: Path to dataset (if None, uses default relative to project root)
        save_results: Whether to save evaluation results
    
    Returns:
        Dictionary with evaluation metrics
    """
    # Handle default path
    if data_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        data_path = os.path.join(project_root, 'data', 'time_dataset.csv')
    
    # Load data
    df = load_data(data_path)
    
    # Split data (we need raw data for LLM, not preprocessed)
    # Use the same random state as baseline model
    from sklearn.model_selection import train_test_split
    
    # Split train+val vs test
    df_temp, df_test = train_test_split(
        df, test_size=0.15, random_state=42
    )
    
    # Split train vs val
    df_train, df_val = train_test_split(
        df_temp, test_size=0.1765, random_state=42  # 0.15 / 0.85 ≈ 0.1765
    )
    
    print(f"Train set: {len(df_train)} samples")
    print(f"Validation set: {len(df_val)} samples")
    print(f"Test set: {len(df_test)} samples")
    
    # Initialize LLM predictor
    try:
        predictor = LLMPredictor()
    except ValueError as e:
        print(f"Error initializing LLM predictor: {e}")
        print("Please set OPENAI_API_KEY environment variable.")
        return None
    
    # Evaluate on validation set
    print("\nEvaluating on validation set...")
    val_predictions = []
    val_actual = df_val['time_spent_minutes'].values
    
    for idx, row in df_val.iterrows():
        pred = predictor.predict_from_dict(row.to_dict())
        val_predictions.append(pred)
        if (len(val_predictions) % 5 == 0):
            print(f"Processed {len(val_predictions)}/{len(df_val)} validation samples...")
    
    val_predictions = np.array(val_predictions)
    val_mae = mean_absolute_error(val_actual, val_predictions)
    val_mape = mean_absolute_percentage_error(val_actual, val_predictions)
    
    print(f"\nValidation Results:")
    print(f"MAE: {val_mae:.2f} minutes")
    print(f"MAPE: {val_mape:.2%}")
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_predictions = []
    test_actual = df_test['time_spent_minutes'].values
    
    for idx, row in df_test.iterrows():
        pred = predictor.predict_from_dict(row.to_dict())
        test_predictions.append(pred)
        if (len(test_predictions) % 5 == 0):
            print(f"Processed {len(test_predictions)}/{len(df_test)} test samples...")
    
    test_predictions = np.array(test_predictions)
    test_mae = mean_absolute_error(test_actual, test_predictions)
    test_mape = mean_absolute_percentage_error(test_actual, test_predictions)
    
    print(f"\nTest Set Results:")
    print(f"MAE: {test_mae:.2f} minutes")
    print(f"MAPE: {test_mape:.2%}")
    
    # Compile results
    results = {
        'val_mae': val_mae,
        'val_mape': val_mape,
        'test_mae': test_mae,
        'test_mape': test_mape,
        'val_predictions': val_predictions.tolist(),
        'test_predictions': test_predictions.tolist()
    }
    
    # Save results
    if save_results:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        models_dir = os.path.join(project_root, 'models')
        os.makedirs(models_dir, exist_ok=True)
        results_path = os.path.join(models_dir, 'llm_results.pkl')
        joblib.dump(results, results_path)
        print(f"\nResults saved to {results_path}")
    
    return results


if __name__ == "__main__":
    # Set save_results=True if you want to save predictions for later analysis
    results = evaluate_llm_model(save_results=False)
    if results:
        print("\n" + "="*50)
        print("LLM Model Evaluation Summary")
        print("="*50)
        print(f"Validation MAE: {results['val_mae']:.2f} minutes")
        print(f"Validation MAPE: {results['val_mape']:.2%}")
        print(f"Test MAE: {results['test_mae']:.2f} minutes")
        print(f"Test MAPE: {results['test_mape']:.2%}")

