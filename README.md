# Student Assignment Completion Time Prediction System

A machine learning system that predicts how long a student will take to complete an assignment using both traditional ML (XGBoost) and LLM-based (OpenAI GPT) approaches. The system is exposed through a unified FastAPI service with AWS deployment capabilities.

## Features

- **Baseline ML Model**: XGBoost regressor trained on student and task features
- **LLM-Based Model**: Prompt-based predictions using OpenAI GPT models
- **Unified API**: Single endpoint supporting both model types
- **AWS Deployment**: Complete Terraform configuration for ECS + ALB deployment
- **Docker Support**: Containerized service for easy deployment

## Project Structure

```
Uluru/
├── data/
│   └── time_dataset.csv          # Training dataset
├── models/                       # Saved models (generated)
│   ├── baseline_model.pkl
│   ├── preprocessor.pkl
│   └── *_results.pkl
├── src/
│   ├── data_preprocessing.py     # Data loading and feature engineering
│   ├── train_baseline.py         # Baseline ML model training
│   ├── evaluate_llm.py           # LLM evaluation script
│   ├── llm_predictor.py          # LLM prompt-based prediction
│   └── model_loader.py           # Model loading utilities
├── terraform/                    # AWS infrastructure as code
│   ├── main.tf
│   ├── variables.tf
│   ├── outputs.tf
│   └── README.md
├── app.py                        # FastAPI prediction service
├── requirements.txt              # Python dependencies
├── Dockerfile                    # Containerization
├── docker-compose.yml            # Local testing
└── README.md                     # This file
```

## Installation

### Prerequisites

- Python 3.9+
- OpenAI API key (for LLM predictions)

### Setup

1. **Clone the repository** (or navigate to the project directory)

2. **Create and activate a conda environment (recommended):**

```bash
conda create -n uluru python=3.9 -y
conda activate uluru
conda install -c conda-forge xgboost -y  # Install xgboost with OpenMP support
pip install -r requirements.txt
```

**Or use pip directly:**

```bash
pip install -r requirements.txt
```

**Note:** On macOS, if you encounter XGBoost OpenMP errors, install xgboost via conda-forge:
```bash
conda install -c conda-forge xgboost
```

3. **Set up environment variables:**

Create a `.env` file (or use `.env.example` as template):

```bash
OPENAI_API_KEY=your_openai_api_key_here
```

## Training Models

### Baseline ML Model

Train the XGBoost baseline model:

```bash
# From project root directory
python -m src.train_baseline
```

Or:

```bash
cd src && python train_baseline.py && cd ..
```

This will:
- Load and preprocess the data
- Train an XGBoost regressor
- Evaluate on validation and test sets
- Save the model to `models/baseline_model.pkl`
- Save the preprocessor to `models/preprocessor.pkl`
- Save evaluation results to `models/baseline_results.pkl`

**Expected Output:**
```
Train set: X samples
Validation set: Y samples
Test set: Z samples

Training XGBoost model...

Validation Results:
MAE: X.XX minutes
MAPE: X.XX%

Model saved to models/baseline_model.pkl

Test Set Results:
MAE: X.XX minutes
MAPE: X.XX%
```

### LLM-Based Model

Evaluate the LLM model on the validation/test set:

```bash
# From project root directory
python -m src.evaluate_llm
```

Or:

```bash
cd src && python evaluate_llm.py && cd ..
```

**Note:** This requires `OPENAI_API_KEY` to be set in your environment.

This will:
- Load the dataset
- Query OpenAI API for each validation/test sample
- Calculate MAE and MAPE metrics
- Optionally save results to `models/llm_results.pkl` (disabled by default)

**Note:** Results saving is optional. To save predictions for later analysis, modify `src/evaluate_llm.py` to set `save_results=True` when calling `evaluate_llm_model()`.

**Important:** This script evaluates the LLM model performance but does NOT train it. The LLM (GPT) is already pre-trained and we only use it via API calls. The dataset is used solely for evaluation purposes.

**Expected Output:**
```
Train set: X samples
Validation set: Y samples
Test set: Z samples

Evaluating on validation set...
Processed 5/Y validation samples...
...

Validation Results:
MAE: X.XX minutes
MAPE: X.XX%

Evaluating on test set...
...

Test Set Results:
MAE: X.XX minutes
MAPE: X.XX%
```

## Running the Prediction Service

### Local Development

Start the FastAPI service:

```bash
python app.py
```

The service will be available at `http://localhost:8000`

### Using Docker

Build and run with Docker:

```bash
docker build -t student-time-prediction .
docker run -p 8000:8000 -e OPENAI_API_KEY=your_key student-time-prediction
```

Or use docker-compose:

```bash
docker-compose up
```

## API Usage

### API Documentation

FastAPI automatically generates interactive API documentation:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

### Health Check

```bash
curl http://localhost:8000/health
```

**Response:**
```json
{
  "status": "healthy",
  "baseline_model_available": true,
  "llm_model_available": true
}
```

### Prediction Endpoint

**POST** `/predict`

**Request Body:**
```json
{
  "model_type": "baseline",
  "student_id": "s001",
  "grade_level": 3,
  "student_type": "fast",
  "task_type": "math_mcq",
  "difficulty": 2,
  "tokens": "Solve 12 multiple-choice math questions focusing on addition and subtraction.",
  "device_type": "desktop",
  "time_of_day": "morning"
}
```

**Response:**
```json
{
  "predicted_time_minutes": 5.23,
  "model_type": "baseline",
  "model_version": "v1"
}
```

### Example Requests

**Using curl (Baseline Model):**

Multi-line format:
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "model_type": "baseline",
    "student_id": "s001",
    "grade_level": 3,
    "student_type": "fast",
    "task_type": "math_mcq",
    "difficulty": 2,
    "tokens": "Solve 12 multiple-choice math questions focusing on addition and subtraction.",
    "device_type": "desktop",
    "time_of_day": "morning"
  }'
```

One-liner format:
```bash
curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" -d '{"model_type": "baseline", "student_id": "s001", "grade_level": 3, "student_type": "fast", "task_type": "math_mcq", "difficulty": 2, "tokens": "Solve 12 multiple-choice math questions focusing on addition and subtraction.", "device_type": "desktop", "time_of_day": "morning"}'
```

**Using curl (LLM Model):**

Multi-line format:
```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "model_type": "llm",
    "student_id": "s001",
    "grade_level": 3,
    "student_type": "fast",
    "task_type": "math_mcq",
    "difficulty": 2,
    "tokens": "Solve 12 multiple-choice math questions focusing on addition and subtraction.",
    "device_type": "desktop",
    "time_of_day": "morning"
  }'
```

One-liner format:
```bash
curl -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" -d '{"model_type": "llm", "student_id": "s001", "grade_level": 3, "student_type": "fast", "task_type": "math_mcq", "difficulty": 2, "tokens": "Solve 12 multiple-choice math questions focusing on addition and subtraction.", "device_type": "desktop", "time_of_day": "morning"}'
```

**With pretty JSON output:**
```bash
curl -s -X POST "http://localhost:8000/predict" -H "Content-Type: application/json" -d '{"model_type": "baseline", "student_id": "s001", "grade_level": 3, "student_type": "fast", "task_type": "math_mcq", "difficulty": 2, "tokens": "Solve 12 multiple-choice math questions focusing on addition and subtraction.", "device_type": "desktop", "time_of_day": "morning"}' | python -m json.tool
```

**Using Python:**
```python
import requests

url = "http://localhost:8000/predict"
data = {
    "model_type": "baseline",
    "student_id": "s001",
    "grade_level": 3,
    "student_type": "fast",
    "task_type": "math_mcq",
    "difficulty": 2,
    "tokens": "Solve 12 multiple-choice math questions focusing on addition and subtraction.",
    "device_type": "desktop",
    "time_of_day": "morning"
}

response = requests.post(url, json=data)
print(response.json())
```

## Evaluation Results

### Evaluation Metric: MAE (Mean Absolute Error)

We use **MAE (Mean Absolute Error)** as our primary evaluation metric, with **MAPE (Mean Absolute Percentage Error)** calculated as a supplementary metric.

**Formulas:**
- **MAE**: `mean(|y_true - y_pred|)` - Average absolute error in minutes
- **MAPE**: `mean(|y_true - y_pred| / y_true) × 100%` - Average percentage error

#### Why MAE Over MAPE?

1. **Interpretability**: MAE is expressed in minutes (e.g., "3.18 minutes error") which is immediately understandable, while MAPE requires mental conversion that varies by task duration.

2. **Fairness**: MAE treats all errors equally. MAPE unfairly penalizes small values:
   - Small task (4.1 min): 0.9 min error → MAPE = 22% (looks large)
   - Large task (50 min): 2.0 min error → MAPE = 4% (looks small, but absolute error is larger!)

3. **Business Alignment**: Users care about absolute time ("off by 3 minutes") rather than relative error ("off by 15%"), which has different meanings for different task durations.

4. **Robustness**: MAE avoids division-by-zero issues and is more stable. Our data range (3.6-50 minutes) is relatively concentrated, making absolute error more meaningful than percentage error.

**Example from our results:**
- MAE: 3.18 minutes → "Average error is about 3 minutes" ✅
- MAPE: 14.62% → For a 5-min task = 0.73 min, for a 50-min task = 7.31 min (same percentage, very different absolute errors!)

### Model Comparison

After training both models, you can compare their performance:

**Baseline Model (XGBoost):**
- **Pros:**
  - Fast inference (< 10ms)
  - No external API dependencies
  - Consistent predictions
  - Lower operational cost
- **Cons:**
  - Requires training data
  - May not capture complex reasoning

**LLM Model (OpenAI GPT):**
- **Pros:**
  - Can leverage task description semantics
  - No training required
  - Potentially better for novel task types
- **Cons:**
  - Slower inference (API call latency)
  - Requires API key and internet connection
  - Higher operational cost per prediction
  - Rate limits apply

### Expected Performance

Performance will vary based on dataset size and characteristics. Typical results:
- **Baseline MAE**: 3-8 minutes (depending on data)
- **LLM MAE**: 4-10 minutes (depending on prompt quality and model)

## AWS Deployment

### Prerequisites

1. AWS CLI configured
2. Terraform installed (>= 1.0)
3. Docker image pushed to ECR (or use public registry)

### Deployment Steps

1. **Build and push Docker image to ECR:**

```bash
# Authenticate to ECR
aws ecr get-login-password --region us-east-1 | docker login --username AWS --password-stdin <account-id>.dkr.ecr.us-east-1.amazonaws.com

# Build image
docker build -t student-time-prediction .

# Tag and push
docker tag student-time-prediction:latest <account-id>.dkr.ecr.us-east-1.amazonaws.com/student-time-prediction:latest
docker push <account-id>.dkr.ecr.us-east-1.amazonaws.com/student-time-prediction:latest
```

2. **Upload model files to S3:**

```bash
# Create S3 bucket (or use existing)
aws s3 mb s3://student-time-prediction-models-dev

# Upload models
aws s3 cp models/baseline_model.pkl s3://student-time-prediction-models-dev/models/baseline_model.pkl
aws s3 cp models/preprocessor.pkl s3://student-time-prediction-models-dev/models/preprocessor.pkl
```

3. **Configure Terraform:**

Create `terraform/terraform.tfvars`:

```hcl
aws_region        = "us-east-1"
project_name      = "student-time-prediction"
environment       = "dev"
container_image   = "<account-id>.dkr.ecr.us-east-1.amazonaws.com/student-time-prediction:latest"
openai_api_key    = "your-openai-api-key"
model_s3_bucket   = "student-time-prediction-models-dev"
subnet_ids        = ["subnet-xxx", "subnet-yyy"]
desired_count     = 1
cpu               = 512
memory            = 1024
```

4. **Deploy infrastructure:**

```bash
cd terraform
terraform init
terraform plan
terraform apply
```

5. **Access the service:**

After deployment, Terraform will output the ALB DNS name. Use it to access the API:

```bash
curl http://<alb-dns-name>/health
```

### Architecture

The AWS deployment uses:
- **ECS Fargate**: Container orchestration (serverless)
- **Application Load Balancer**: Request routing and health checks
- **S3**: Model storage
- **Secrets Manager**: Secure storage of OpenAI API key
- **CloudWatch**: Logging and monitoring
- **IAM Roles**: Secure access to AWS services

### Monitoring

- **CloudWatch Logs**: Application logs at `/ecs/student-time-prediction-{env}`
- **CloudWatch Metrics**: ECS service metrics (CPU, memory, request count)
- **ALB Metrics**: Request count, latency, error rates

### Scaling

To scale the service:
- Update `desired_count` in Terraform variables
- Or configure auto-scaling based on CPU/memory metrics

### Cleanup

To destroy all resources:

```bash
cd terraform
terraform destroy
```

## Development

### Running Tests

You can test individual components:

```bash
# Test data preprocessing
python -m src.data_preprocessing

# Test model loading
python -m src.model_loader

# Test LLM predictor (requires API key)
python -m src.llm_predictor
```

### Code Structure

- `src/data_preprocessing.py`: Handles data loading, feature engineering, and train/val/test splits
- `src/train_baseline.py`: Trains and evaluates the XGBoost model
- `src/evaluate_llm.py`: Evaluates the LLM model on validation/test sets (note: does not train the LLM, only evaluates it)
- `src/llm_predictor.py`: LLM prediction logic with rate limiting
- `src/model_loader.py`: Utilities for loading saved models
- `app.py`: FastAPI service with prediction endpoints

## Troubleshooting

### Model Not Found Error

If you see "Model file not found", ensure you've trained the baseline model first:
```bash
python -m src.train_baseline
```

### LLM Predictor Not Available

If LLM predictions fail, check:
1. `OPENAI_API_KEY` is set in environment
2. API key is valid
3. You have sufficient API credits
4. Rate limits haven't been exceeded

### XGBoost OpenMP Error (macOS)

If you see `XGBoostError: XGBoost Library (libxgboost.dylib) could not be loaded`, install xgboost via conda:

```bash
conda install -c conda-forge xgboost
```

This installs xgboost with the required OpenMP runtime libraries.

### Docker Build Fails

Ensure:
- Docker is running
- All files are in the correct locations
- `requirements.txt` is valid

### AWS Deployment Issues

- Verify AWS credentials are configured
- Check that subnet IDs are valid
- Ensure ECR repository exists (or create it)
- Verify IAM permissions for Terraform

## License

This project is provided as-is for educational and demonstration purposes.

## Contributing

This is a demonstration project. For production use, consider:
- Adding comprehensive unit tests
- Implementing model versioning
- Adding request validation and sanitization
- Setting up CI/CD pipelines
- Implementing caching for LLM predictions
- Adding authentication/authorization
- Setting up monitoring and alerting

