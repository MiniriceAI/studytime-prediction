"""
Train baseline ML model (XGBoost) for student assignment time prediction.
"""
import numpy as np
import joblib
import os
import sys
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
import xgboost as xgb

# Handle imports for both module and script execution
try:
    from .data_preprocessing import load_data, preprocess_data, split_data
    from .config_loader import get_value
except ImportError:
    # If relative import fails, try absolute import (when running as script)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.data_preprocessing import load_data, preprocess_data, split_data
    from src.config_loader import get_value


def train_baseline_model(X_train, y_train, X_val, y_val, model_path='models/baseline_model.pkl'):
    """
    Train XGBoost regression model.
    
    Args:
        X_train: Training features
        y_train: Training targets
        X_val: Validation features
        y_val: Validation targets
        model_path: Path to save the model
    
    Returns:
        Trained model
    """
    # Load config values
    n_estimators = get_value('model', 'n_estimators', 100)
    max_depth = get_value('model', 'max_depth', 6)
    learning_rate = get_value('model', 'learning_rate', 0.1)
    random_state = get_value('model', 'random_state', 42)
    objective = get_value('model', 'objective', 'reg:squarederror')
    
    # Initialize XGBoost regressor
    model = xgb.XGBRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        random_state=random_state,
        objective=objective
    )
    
    # Train the model
    print("Training XGBoost model...")
    model.fit(X_train, y_train)
    
    # Evaluate on validation set
    y_pred = model.predict(X_val)
    mae = mean_absolute_error(y_val, y_pred)
    mape = mean_absolute_percentage_error(y_val, y_pred)
    
    print(f"\nValidation Results:")
    print(f"MAE: {mae:.2f} minutes")
    print(f"MAPE: {mape:.2%}")
    
    # Save model
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    print(f"\nModel saved to {model_path}")
    
    return model


def evaluate_model(model, X_test, y_test):
    """Evaluate model on test set."""
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    mape = mean_absolute_percentage_error(y_test, y_pred)
    
    print(f"\nTest Set Results:")
    print(f"MAE: {mae:.2f} minutes")
    print(f"MAPE: {mape:.2%}")
    
    return mae, mape


if __name__ == "__main__":
    # Load and preprocess data
    # Handle paths relative to project root
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    data_path = os.path.join(project_root, 'data', 'time_dataset.csv')
    models_dir = os.path.join(project_root, 'models')
    
    df = load_data(data_path)
    
    # Preprocess
    X, y, preprocessor, feature_names = preprocess_data(df)
    
    # Split data
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    
    # Train model
    model_path = os.path.join(models_dir, 'baseline_model.pkl')
    model = train_baseline_model(X_train, y_train, X_val, y_val, model_path=model_path)
    
    # Evaluate on test set
    test_mae, test_mape = evaluate_model(model, X_test, y_test)
    
    # Save evaluation results
    results = {
        'val_mae': mean_absolute_error(y_val, model.predict(X_val)),
        'val_mape': mean_absolute_percentage_error(y_val, model.predict(X_val)),
        'test_mae': test_mae,
        'test_mape': test_mape
    }
    
    results_path = os.path.join(models_dir, 'baseline_results.pkl')
    joblib.dump(results, results_path)
    print(f"\nEvaluation results saved to {results_path}")

