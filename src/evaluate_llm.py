"""
Evaluate LLM-based model on validation/test set.

Supports both fine-tuned Phi-2 model and OpenAI API-based evaluation.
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
    from .config_loader import get_config, get_value
except ImportError:
    # If relative import fails, try absolute import (when running as script)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.llm_predictor import LLMPredictor
    from src.data_preprocessing import load_data
    from src.config_loader import get_config, get_value


def evaluate_llm_model(data_path=None, save_results=False, use_finetuned=None):
    """
    Evaluate LLM model on validation and test sets.
    
    Args:
        data_path: Path to dataset (if None, uses default relative to project root)
        save_results: Whether to save evaluation results
        use_finetuned: Whether to use fine-tuned model (if None, uses config)
    
    Returns:
        Dictionary with evaluation metrics
    """
    # Handle default path
    if data_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        default_path = get_value('data', 'data_path', 'data/time_dataset.csv')
        if not os.path.isabs(default_path):
            data_path = os.path.join(project_root, default_path)
        else:
            data_path = default_path
    
    # Load data
    df = load_data(data_path)
    
    # Split data (we need raw data for LLM, not preprocessed)
    # Use the same random state as baseline model
    from sklearn.model_selection import train_test_split
    
    # Get config values
    test_size = get_value('data', 'test_size', 0.15)
    val_size = get_value('data', 'val_size', 0.15)
    random_state = get_value('data', 'random_state', 42)
    
    # Split train+val vs test
    df_temp, df_test = train_test_split(
        df, test_size=test_size, random_state=random_state
    )
    
    # Split train vs val
    val_size_adjusted = val_size / (1 - test_size)  # Adjust for remaining data
    df_train, df_val = train_test_split(
        df_temp, test_size=val_size_adjusted, random_state=random_state
    )
    
    print(f"Train set: {len(df_train)} samples")
    print(f"Validation set: {len(df_val)} samples")
    print(f"Test set: {len(df_test)} samples")
    
    # Initialize LLM predictor
    try:
        if use_finetuned is None:
            cfg = get_config('llm_finetune')
            use_finetuned = cfg.get('use_finetuned', True)
        
        predictor = LLMPredictor(use_finetuned=use_finetuned)
        if use_finetuned:
            print("Using fine-tuned Phi-2 model")
        else:
            print("Using OpenAI API")
    except Exception as e:
        print(f"Error initializing LLM predictor: {e}")
        if not use_finetuned:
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
        results_path_config = get_value('llm_finetune', 'results_path', 'models/llm_results.pkl')
        if not os.path.isabs(results_path_config):
            models_dir = os.path.join(project_root, 'models')
            os.makedirs(models_dir, exist_ok=True)
            results_path = os.path.join(models_dir, os.path.basename(results_path_config))
        else:
            results_path = results_path_config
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

