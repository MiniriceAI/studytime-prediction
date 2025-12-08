# Models Directory

This directory contains the trained models and preprocessors for the StudyTime Prediction system.

## Required Files (Committed to Repository)

- **`baseline_model.pkl`**: Trained XGBoost baseline model for time prediction
- **`preprocessor.pkl`**: Fitted preprocessing pipeline (StandardScaler, OneHotEncoder, feature names)

These files are required for the API service to make predictions using the baseline model.

## Excluded Files (Not Committed)

- **`baseline_results.pkl`**: Evaluation results (MAE, MAPE) - generated during training
- **`llm_results.pkl`**: LLM evaluation results - generated during evaluation

## Usage

The model files are automatically loaded by the API service on startup. For AWS deployment, these files should be:

1. **Option 1**: Included in the Docker image (current approach)
2. **Option 2**: Downloaded from S3 at container startup (using `docker-entrypoint.sh`)
3. **Option 3**: Mounted via EFS volume

## Regenerating Models

To regenerate the models, run:

```bash
python -m src.train_baseline
```

This will create/update:
- `baseline_model.pkl`
- `preprocessor.pkl`
- `baseline_results.pkl` (evaluation metrics)

## File Sizes

- `baseline_model.pkl`: ~119 KB
- `preprocessor.pkl`: ~4.6 KB

Total: ~124 KB (small enough to commit to repository)


