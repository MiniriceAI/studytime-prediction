"""
Utility functions for loading fine-tuned Phi-2 model with LoRA.
"""
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# Handle imports for both module and script execution
try:
    from .config_loader import get_config, get_value
except ImportError:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.config_loader import get_config, get_value


def load_phi2_model(model_path=None, base_model_name=None, device=None):
    """
    Load Phi-2 model with LoRA weights.
    
    Args:
        model_path: Path to fine-tuned LoRA model directory
        base_model_name: Base model name (if None, uses config)
        device: Device to load model on ('cuda', 'cpu', or None for auto)
    
    Returns:
        Tuple of (model, tokenizer)
    """
    # Get config values
    cfg = get_config('llm_finetune')
    if model_path is None:
        model_path = cfg.get('model_path', 'models/phi2_lora')
    if base_model_name is None:
        base_model_name = cfg.get('model_name', 'microsoft/phi-2')
    
    # Handle relative paths
    if not os.path.isabs(model_path):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        model_path = os.path.join(project_root, model_path)
    
    # Determine device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Loading base model: {base_model_name}")
    print(f"Loading LoRA weights from: {model_path}")
    print(f"Using device: {device}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load base model
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True
    )
    
    # Load LoRA weights
    if os.path.exists(model_path):
        model = PeftModel.from_pretrained(model, model_path)
        print("✓ LoRA weights loaded")
    else:
        print(f"Warning: LoRA model path {model_path} does not exist. Using base model only.")
    
    # Move to device if not using device_map
    if device != "cuda" or not torch.cuda.is_available():
        model = model.to(device)
    
    model.eval()  # Set to evaluation mode
    
    return model, tokenizer

