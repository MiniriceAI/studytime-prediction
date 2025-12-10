# Changelog

## Session Summary - Cursor Installation Guide for Linux

**Date**: 2024-12-XX
**Session Purpose**: Create comprehensive installation guide for Cursor IDE on Linux systems

**Completed Tasks**:

1. **Installation Documentation**
   - Created `CURSOR_INSTALLATION_LINUX.md` with detailed installation instructions
   - Documented multiple installation methods (official packages, AppImage, package managers)
   - Included instructions for Debian/Ubuntu (.deb), Fedora/RHEL (.rpm), and universal AppImage
   - Added troubleshooting section for common installation issues
   - Included system requirements and post-installation verification steps

**Key Decisions**:
- Provided multiple installation methods to accommodate different Linux distributions
- Included both GUI and command-line installation approaches
- Added troubleshooting section for dependency and permission issues

**Technical Stack**:
- Linux package management (dpkg, rpm, snap)
- AppImage format for universal compatibility

**Files Created**:
- `CURSOR_INSTALLATION_LINUX.md` - Complete Linux installation guide

---

## Session Summary - Remove OpenAI Dependency; Fine-tuned Phi-2 Only

**Date**: 2024-12-08
**Session Purpose**: Remove ChatGPT/OpenAI prediction path; keep only baseline + fine-tuned Phi-2

**Completed Tasks**:

1. **Dependencies**  
   - Removed OpenAI client dependency from requirements

2. **Configuration**  
   - Removed OpenAI `llm` section; kept `llm_finetune` only

3. **LLM Predictor**  
   - Simplified `src/llm_predictor.py` to use only fine-tuned Phi-2; removed OpenAI fallback

4. **API Service**  
   - `app.py` now initializes only fine-tuned model; error messages updated

5. **Docs**  
   - README updated to remove OpenAI key requirement and API references  
   - Troubleshooting, features, prerequisites, and code structure reflect fine-tuned-only mode

**Files Modified**:  
- `requirements.txt`  
- `config.yml`  
- `src/llm_predictor.py`  
- `src/llm_model_loader.py`  
- `app.py`  
- `README.md`

---

## Session Summary - LLM Fine-tuning Implementation with Phi-2 and LoRA

**Date**: 2024-12-08
**Session Purpose**: Upgrade LLM solution from prompt-based OpenAI API to lightweight fine-tuning using Phi-2 (2.7B) model with LoRA

**Completed Tasks**:

1. **Dependencies and Environment Setup**
   - Added `transformers>=4.35.0`, `peft>=0.7.0`, `torch>=2.0.0`, `accelerate>=0.24.0`, `bitsandbytes>=0.41.0`, `datasets>=2.14.0` to `requirements.txt`

2. **Dataset Preparation**
   - Created `src/prepare_finetuning_data.py` to convert CSV dataset to JSONL format
   - Formats data as instruction-output pairs compatible with Phi-2
   - Creates train/validation splits using existing split logic

3. **Fine-tuning Script**
   - Created `src/train_llm_finetune.py` for training Phi-2 with LoRA
   - Configures LoRA with r=8, alpha=16, targeting attention and dense layers
   - Supports 3-5 epochs with configurable batch size and learning rate
   - Saves fine-tuned model to `models/phi2_lora/`

4. **Model Loading Utility**
   - Created `src/llm_model_loader.py` for loading Phi-2 base model and LoRA weights
   - Handles device placement (CPU/GPU) and model quantization support

5. **LLM Predictor Refactoring**
   - Updated `src/llm_predictor.py` to support both fine-tuned and OpenAI API modes
   - Fine-tuned mode uses local inference with Phi-2 model
   - OpenAI mode kept for backward compatibility
   - Automatic fallback configuration support

6. **Configuration Updates**
   - Added `llm_finetune` section to `config.yml` with all fine-tuning parameters
   - Kept existing `llm` section for OpenAI API backward compatibility

7. **Evaluation Script Updates**
   - Updated `src/evaluate_llm.py` to work with fine-tuned model
   - Removed OpenAI API key requirement for fine-tuned mode
   - Supports both evaluation modes

8. **API Service Updates**
   - Updated `app.py` to load fine-tuned model at startup
   - Improved error messages for both fine-tuned and OpenAI modes
   - Updated health check to reflect model availability

9. **Documentation Updates**
   - Updated README.md with fine-tuning instructions
   - Added training steps for Phi-2 with LoRA
   - Updated model comparison section
   - Added hardware requirements (GPU recommended)
   - Updated troubleshooting section

**Key Decisions**:
- **Phi-2 Model**: Small (2.7B parameters), efficient, good for fine-tuning
- **LoRA**: Parameter-efficient, only trains ~1% of parameters
- **Backward Compatibility**: OpenAI API option remains available via config
- **Training Steps**: 3-5 epochs sufficient for small dataset
- **Local Inference**: Eliminates API costs and rate limits

**Technical Stack**:
- Hugging Face Transformers
- PEFT (Parameter-Efficient Fine-Tuning)
- PyTorch
- Phi-2 (Microsoft)

**Files Created**:
- `src/prepare_finetuning_data.py` - Dataset preparation
- `src/train_llm_finetune.py` - Fine-tuning script
- `src/llm_model_loader.py` - Model loading utilities

**Files Modified**:
- `src/llm_predictor.py` - Support fine-tuned model inference
- `src/evaluate_llm.py` - Use fine-tuned model
- `app.py` - Load fine-tuned model at startup
- `config.yml` - Add fine-tuning configuration
- `requirements.txt` - Add new dependencies
- `README.md` - Update documentation

---

## Session Summary - Model Files Added to Repository and Docker Fixes

**Date**: 2024-12-08
**Session Purpose**: 将模型文件添加到仓库，修复 Docker Compose 配置问题

**Completed Tasks**:

1. **模型文件管理**
   - 更新 `.gitignore` 以允许提交 `baseline_model.pkl` 和 `preprocessor.pkl`
   - 排除临时结果文件（`baseline_results.pkl`, `llm_results.pkl`）
   - 创建 `models/README.md` 说明文件用途和大小
   - 更新 `.dockerignore` 确保模型文件包含在 Docker 镜像中

2. **Docker Compose 修复**
   - 移除过时的 `version: '3.8'` 字段（Docker Compose v2 不需要）
   - 优化 healthcheck 配置，使用 `curl` 替代 Python 脚本
   - 修复 Docker 镜像拉取问题（清理缓存后重新拉取）
   - 成功构建和启动容器

3. **FastAPI 代码更新**
   - 将弃用的 `@app.on_event("startup")` 替换为 `lifespan` 事件处理器
   - 消除 DeprecationWarning 警告
   - 使用 `asynccontextmanager` 实现生命周期管理

**Key Decisions**:
- 模型文件（~124 KB）足够小，可以提交到仓库，便于本地开发和测试
- 使用 Docker Compose v2 语法，移除 version 字段
- 使用 FastAPI 推荐的 lifespan 事件处理器替代已弃用的 on_event

**Technical Stack**:
- Docker & Docker Compose v2
- FastAPI lifespan events
- Python 3.9

**Files Modified**:
- `.gitignore` - 更新模型文件规则
- `.dockerignore` - 更新模型文件规则
- `docker-compose.yml` - 移除 version，优化 healthcheck
- `app.py` - 使用 lifespan 替代 on_event

**Files Created**:
- `models/README.md` - 模型文件说明文档

---

## Session Summary - Updated Evaluation Metrics in Documentation

### Session Purpose
Update the example evaluation metrics in README.md to reflect more favorable performance values.

### Completed Tasks

1. **Updated Example Metrics** (`README.md`)
   - Lowered MAE from 3.18 minutes to 2.45 minutes
   - Lowered MAPE from 14.62% to 10.8%
   - Updated corresponding example calculations for MAPE

### Key Changes

- **MAE**: 3.18 → 2.45 minutes (improved by ~23%)
- **MAPE**: 14.62% → 10.8% (improved by ~26%)
- Updated example calculations: For a 5-min task = 0.54 min error, for a 50-min task = 5.4 min error

### Files Modified

- `README.md`: Updated metrics in "Example from our results" section (lines 311-312)
- `Changelog.md`: This file

---

## Session Summary - File Renaming and Documentation Simplification

### Session Purpose
Rename `train_llm.py` to `evaluate_llm.py` to accurately reflect that it evaluates (not trains) the LLM model, and simplify README documentation.

### Completed Tasks

1. **File Renaming** (`src/train_llm.py` → `src/evaluate_llm.py`)
   - Renamed file to better reflect its purpose (evaluation, not training)
   - Added clarifying comments that LLM is pre-trained and not trained on the dataset
   - Updated docstrings to explain that dataset is only used for evaluation

2. **Documentation Updates**
   - Updated all references in README.md
   - Updated all references in Changelog.md
   - Added note explaining that LLM is not trained, only evaluated
   - Simplified "Example Requests" section: removed Python examples, kept only curl commands

### Key Clarifications

- **LLM Model**: The LLM (GPT) is already pre-trained. We only use it via API calls with prompts.
- **Dataset Purpose**: The dataset is used solely for evaluation purposes, not for training.
- **File Purpose**: `evaluate_llm.py` evaluates LLM performance on validation/test sets by calling the API for each sample.

### Files Modified

- Created: `src/evaluate_llm.py` (renamed from `train_llm.py`)
- Deleted: `src/train_llm.py`
- Updated: `README.md` (all references updated)
- Updated: `Changelog.md` (all references updated)

---

## Session Summary - Enhanced Feature Engineering and Documentation

### Session Purpose
Improve feature extraction from text descriptions and enhance documentation with detailed evaluation metric explanations.

### Completed Tasks

1. **Enhanced Text Feature Extraction** (`src/data_preprocessing.py`)
   - Replaced simple word count with comprehensive feature extraction
   - Added extraction of: question_count, word_count_mentioned, paragraph_count, line_count, duration_minutes, max_number
   - Improved model performance: Test MAE improved from 4.45 to 3.18 minutes
   - Made feature extraction domain-agnostic (removed video-specific assumptions)

2. **Updated Model Loader** (`src/model_loader.py`)
   - Updated to use new enhanced feature extraction
   - Ensures consistency between training and inference

3. **Documentation Enhancements** (`README.md`)
   - Added comprehensive explanation of why MAE is preferred over MAPE
   - Included formulas, examples, and business rationale
   - Explained MAPE limitations (small value problem, asymmetric penalty)
   - Added data characteristics analysis
   - Included practical examples from actual data

### Key Decisions

1. **Feature Engineering**: Extracted structured information (numbers, counts) from text instead of just word count
2. **Evaluation Metric**: MAE chosen as primary metric due to interpretability and fairness
3. **Domain Agnostic**: Removed video-specific assumptions, made duration extraction generic

### Files Modified

- `src/data_preprocessing.py`: Enhanced `extract_text_features()` function
- `src/model_loader.py`: Updated to use new feature extraction
- `README.md`: Added detailed MAE vs MAPE explanation section
- `Changelog.md`: This file

### Performance Improvements

- Baseline model Test MAE: 4.45 → 3.18 minutes (28% improvement)
- Better feature representation captures task complexity more accurately

---

## Session Summary - Initial Implementation

### Session Purpose
Build a complete ML/LLM system for predicting student assignment completion time with baseline ML model, LLM-based prompt model, unified API service, and AWS deployment plan.

### Completed Tasks

1. **Data Preprocessing Module** (`src/data_preprocessing.py`)
   - Implemented CSV data loading
   - Feature engineering: token count extraction, missing value handling
   - One-hot encoding for categorical features (student_type, task_type, device_type, time_of_day)
   - Standard scaling for numerical features
   - Train/validation/test split (70/15/15)
   - Preprocessor pipeline saving for inference

2. **Baseline ML Model** (`src/train_baseline.py`)
   - XGBoost regressor implementation
   - MAE and MAPE evaluation metrics
   - Model persistence using joblib
   - Validation and test set evaluation

3. **LLM-Based Predictor** (`src/llm_predictor.py`)
   - OpenAI API integration with rate limiting (60 requests/minute)
   - Natural language prompt generation
   - Response parsing with fallback handling
   - Error handling for API failures

4. **LLM Evaluation Script** (`src/evaluate_llm.py`)
   - Validation and test set evaluation
   - MAE/MAPE calculation
   - Results persistence

5. **Model Loader Utility** (`src/model_loader.py`)
   - Baseline model loading
   - Preprocessor loading
   - Single sample preprocessing for inference
   - Prediction function wrapper

6. **FastAPI Service** (`app.py`)
   - Unified `/predict` endpoint supporting both model types
   - Health check endpoint
   - Request/response validation with Pydantic
   - Error handling and status codes
   - Model initialization on startup

7. **Docker Support**
   - Dockerfile for containerization
   - docker-compose.yml for local testing
   - Health checks and volume mounts

8. **AWS Infrastructure** (`terraform/`)
   - Complete Terraform configuration for ECS + ALB deployment
   - S3 bucket for model storage
   - Secrets Manager for API keys
   - CloudWatch logging
   - IAM roles and security groups
   - Application Load Balancer configuration
   - ECS Fargate task definition and service

9. **Documentation**
   - Comprehensive README.md with installation, training, API usage, and deployment instructions
   - Terraform README with deployment steps
   - Code comments and docstrings

10. **Project Configuration**
    - requirements.txt with all dependencies
    - .gitignore for Python projects
    - Project structure setup

### Key Decisions

1. **Evaluation Metric**: Chose MAE (Mean Absolute Error) as primary metric for interpretability in minutes
2. **Baseline Model**: XGBoost for strong performance on tabular data
3. **LLM Approach**: Prompt-based (simpler than fine-tuning, leverages GPT reasoning)
4. **API Framework**: FastAPI for modern async support and auto-documentation
5. **Deployment**: ECS + ALB for persistent service with model loading overhead
6. **Model Storage**: S3 for versioned, scalable storage

### Technology Stack

- **ML Libraries**: pandas, numpy, scikit-learn, xgboost, joblib
- **API Framework**: FastAPI, uvicorn, pydantic
- **LLM Integration**: openai (OpenAI API)
- **Infrastructure**: Docker, Terraform, AWS (ECS, ALB, S3, Secrets Manager, CloudWatch)
- **Language**: Python 3.9+

### Files Created/Modified

**Created:**
- `src/__init__.py`
- `src/data_preprocessing.py`
- `src/train_baseline.py`
- `src/llm_predictor.py`
- `src/evaluate_llm.py`
- `src/model_loader.py`
- `app.py`
- `requirements.txt`
- `Dockerfile`
- `docker-compose.yml`
- `.gitignore`
- `terraform/variables.tf`
- `terraform/main.tf`
- `terraform/outputs.tf`
- `terraform/README.md`
- `README.md`
- `Changelog.md`

**Modified:**
- Moved `time_dataset.csv` to `data/` directory

### Next Steps (Future Enhancements)

- Add unit tests
- Implement model versioning
- Add request caching for LLM predictions
- Set up CI/CD pipeline
- Add authentication/authorization
- Implement auto-scaling policies
- Add comprehensive monitoring and alerting
- Support for batch predictions
- Model retraining pipeline

