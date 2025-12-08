"""
LLM-based predictor using fine-tuned Phi-2 model (no OpenAI dependency).
"""
import os
import re
import torch
from typing import Optional, Dict

# Handle imports for both module and script execution
try:
    from .config_loader import get_config
    from .llm_model_loader import load_phi2_model
except ImportError:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.config_loader import get_config
    from src.llm_model_loader import load_phi2_model


class LLMPredictor:
    """LLM-based predictor using fine-tuned Phi-2."""
    
    def __init__(self, use_finetuned: Optional[bool] = None):
        """
        Initialize LLM predictor.
        
        Args:
            use_finetuned: Whether to use fine-tuned model (default True)
        """
        cfg_finetune = get_config('llm_finetune')
        if use_finetuned is None:
            use_finetuned = cfg_finetune.get('use_finetuned', True)
        self.use_finetuned = use_finetuned
        
        if not self.use_finetuned:
            raise ValueError("OpenAI mode has been removed. Set use_finetuned=True to use the fine-tuned model.")
        
        self._init_finetuned_model()
    
    def _init_finetuned_model(self):
        """Initialize fine-tuned Phi-2 model."""
        cfg = get_config('llm_finetune')
        model_path = cfg.get('model_path', 'models/phi2_lora')
        
        self.model, self.tokenizer = load_phi2_model(model_path=model_path)
        self.device = next(self.model.parameters()).device
        
        # Get generation config
        self.max_new_tokens = cfg.get('max_new_tokens', 10)
        self.temperature = cfg.get('temperature', 0.3)
        
        print("✓ Fine-tuned Phi-2 model loaded")
    
    def _create_prompt(self, student_id: str, grade_level: int, student_type: str,
                      task_type: str, difficulty: int, tokens: str, 
                      device_type: str, time_of_day: str) -> str:
        """
        Create a natural language prompt for the LLM.
        
        Args:
            student_id: Student identifier
            grade_level: Grade level (1-12)
            student_type: Student type (fast, average, slow, or missing)
            task_type: Type of task
            difficulty: Difficulty level (1-5)
            tokens: Task description
            device_type: Device type (mobile, desktop, tablet)
            time_of_day: Time of day (morning, afternoon, evening)
        
        Returns:
            Formatted prompt string
        """
        student_type_desc = student_type if student_type and str(student_type) != 'nan' else 'average'
        
        prompt = f"""A {student_type_desc} student in grade {grade_level} needs to complete a {task_type} assignment with difficulty level {difficulty} on a {device_type} device during {time_of_day}. The task description is: {tokens}.

Estimate how many minutes this will take. Respond with only a number (no units, no explanation)."""
        
        return prompt
    
    def _parse_response(self, response_text: str) -> float:
        """
        Parse numeric response from LLM.
        
        Args:
            response_text: Raw response from LLM
        
        Returns:
            Parsed time in minutes
        """
        # Extract first number from response
        numbers = re.findall(r'\d+\.?\d*', response_text)
        if numbers:
            return float(numbers[0])
        else:
            # Default fallback if no number found
            return 15.0  # Average estimate
    
    def predict(self, student_id: str, grade_level: int, student_type: Optional[str],
                task_type: str, difficulty: int, tokens: str, 
                device_type: str, time_of_day: str) -> float:
        """Predict completion time using fine-tuned model."""
        prompt = self._create_prompt(
            student_id, grade_level, student_type or 'average',
            task_type, difficulty, tokens, device_type, time_of_day
        )
        return self._predict_finetuned(prompt)
    
    def _predict_finetuned(self, prompt: str) -> float:
        """Predict using fine-tuned Phi-2 model."""
        try:
            # Tokenize
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            
            # Generate
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode
            generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            
            # Extract only the generated part (after the prompt)
            response_text = generated_text[len(prompt):].strip()
            
            # Parse response
            predicted_time = self._parse_response(response_text)
            return predicted_time
        
        except Exception as e:
            print(f"Error in fine-tuned model prediction: {e}")
            return 15.0  # Default fallback
    
    def predict_from_dict(self, data: Dict) -> float:
        """
        Predict from a dictionary of features.
        
        Args:
            data: Dictionary with keys matching predict() arguments
        
        Returns:
            Predicted time in minutes
        """
        return self.predict(
            student_id=data.get('student_id', ''),
            grade_level=data.get('grade_level'),
            student_type=data.get('student_type'),
            task_type=data.get('task_type'),
            difficulty=data.get('difficulty'),
            tokens=data.get('tokens', ''),
            device_type=data.get('device_type'),
            time_of_day=data.get('time_of_day')
        )


if __name__ == "__main__":
    # Example usage
    import os
    from dotenv import load_dotenv
    
    load_dotenv()
    
    # Try fine-tuned model first
    try:
        predictor = LLMPredictor(use_finetuned=True)
        print("Using fine-tuned model")
    except Exception as e:
        print(f"Fine-tuned model not available: {e}")
        print("Falling back to OpenAI API...")
        predictor = LLMPredictor(use_finetuned=False)
    
    # Test prediction
    result = predictor.predict(
        student_id="s001",
        grade_level=3,
        student_type="fast",
        task_type="math_mcq",
        difficulty=2,
        tokens="Solve 12 multiple-choice math questions focusing on addition and subtraction.",
        device_type="desktop",
        time_of_day="morning"
    )
    
    print(f"Predicted time: {result:.2f} minutes")
