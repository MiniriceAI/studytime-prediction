"""
FastAPI prediction service for student assignment time prediction.
Supports both baseline ML model and LLM-based predictions.
"""
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.model_loader import predict_baseline
from src.llm_predictor import LLMPredictor
from src.config_loader import get_config, get_value

# Load API config
api_title = get_value('api', 'title', 'StudyTime Prediction API')
api_version = get_value('api', 'version', '1.0.0')

# Global model instances (loaded once at startup)
baseline_model_loaded = False
llm_predictor: Optional[LLMPredictor] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown events."""
    global baseline_model_loaded, llm_predictor
    
    # Startup: Initialize models
    from src.config_loader import get_value
    baseline_model_path = get_value('model', 'model_path', 'models/baseline_model.pkl')
    
    if os.path.exists(baseline_model_path):
        baseline_model_loaded = True
        print(f"Baseline model found at {baseline_model_path} - will be loaded on first prediction request")
    else:
        print(f"Warning: Baseline model not found at {baseline_model_path}")
        print("Note: For AWS deployment, ensure models are downloaded from S3 before starting the service")
    
    # Initialize LLM predictor (fine-tuned or OpenAI)
    try:
        from src.config_loader import get_config
        cfg = get_config('llm_finetune')
        use_finetuned = cfg.get('use_finetuned', True)
        llm_predictor = LLMPredictor(use_finetuned=use_finetuned)
        if use_finetuned:
            print("Fine-tuned Phi-2 model initialized")
        else:
            print("OpenAI API client initialized")
    except Exception as e:
        print(f"Warning: LLM predictor not initialized: {e}")
        try:
            cfg = get_config('llm_finetune')
            if not cfg.get('use_finetuned', True):
                print("LLM predictions will not be available until OPENAI_API_KEY is set")
            else:
                print("LLM predictions will not be available until fine-tuned model is trained")
        except:
            print("LLM predictions will not be available")
    
    yield  # Application runs here
    
    # Shutdown: Cleanup (if needed)
    print("Shutting down...")


app = FastAPI(
    title=api_title,
    description="Predict how long a student will take to complete an assignment",
    version=api_version,
    lifespan=lifespan
)


class PredictionRequest(BaseModel):
    """Request model for prediction endpoint."""
    model_type: str = Field(..., description="Model type: 'baseline' or 'llm'")
    student_id: str = Field(..., description="Student identifier")
    grade_level: int = Field(..., ge=1, le=12, description="Grade level (1-12)")
    student_type: Optional[str] = Field(None, description="Student type: fast, average, slow")
    task_type: str = Field(..., description="Task type: math_mcq, reading, writing, coding, video, etc.")
    difficulty: int = Field(..., ge=1, le=5, description="Difficulty level (1-5)")
    tokens: str = Field(..., description="Task description")
    device_type: str = Field(..., description="Device type: mobile, desktop, tablet")
    time_of_day: str = Field(..., description="Time of day: morning, afternoon, evening")


class PredictionResponse(BaseModel):
    """Response model for prediction endpoint."""
    predicted_time_minutes: float = Field(..., description="Predicted completion time in minutes")
    model_type: str = Field(..., description="Model type used for prediction")
    model_version: str = Field(default="v1", description="Model version")


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "baseline_model_available": baseline_model_loaded,
        "llm_model_available": llm_predictor is not None
    }


@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """
    Predict assignment completion time.
    
    Args:
        request: Prediction request with model type and features
    
    Returns:
        Prediction response with estimated time
    """
    try:
        if request.model_type == "baseline":
            # Use baseline ML model
            from src.config_loader import get_value
            baseline_model_path = get_value('model', 'model_path', 'models/baseline_model.pkl')
            
            if not baseline_model_loaded:
                # Try to load model
                if not os.path.exists(baseline_model_path):
                    raise HTTPException(
                        status_code=503,
                        detail=f"Baseline model not found at {baseline_model_path}. Please ensure model is available."
                    )
            
            prediction = predict_baseline(request.dict())
            
            return PredictionResponse(
                predicted_time_minutes=round(prediction, 2),
                model_type="baseline",
                model_version="v1"
            )
        
        elif request.model_type == "llm":
            # Use LLM model (fine-tuned or OpenAI)
            if llm_predictor is None:
                cfg = get_config('llm_finetune')
                if cfg.get('use_finetuned', True):
                    detail_msg = "LLM predictor not available. Please train the fine-tuned model first."
                else:
                    detail_msg = "LLM predictor not available. Please set OPENAI_API_KEY environment variable."
                raise HTTPException(
                    status_code=503,
                    detail=detail_msg
                )
            
            prediction = llm_predictor.predict_from_dict(request.dict())
            
            return PredictionResponse(
                predicted_time_minutes=round(prediction, 2),
                model_type="llm",
                model_version="v1"
            )
        
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid model_type: {request.model_type}. Must be 'baseline' or 'llm'."
            )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction error: {str(e)}"
        )


@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "message": api_title,
        "version": api_version,
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "docs": "/docs"
        }
    }


if __name__ == "__main__":
    import uvicorn
    api_host = get_value('api', 'host', '0.0.0.0')
    api_port = get_value('api', 'port', 8000)
    uvicorn.run(app, host=api_host, port=api_port)

