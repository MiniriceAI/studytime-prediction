"""
LLM-based predictor using OpenAI API for student assignment time prediction.
"""
import os
import time
import re
from typing import Optional, Dict
from openai import OpenAI

# Handle imports for both module and script execution
try:
    from .config_loader import get_value
except ImportError:
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.config_loader import get_value


class LLMPredictor:
    """LLM-based predictor with rate limiting."""
    
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None, 
                 rate_limit: Optional[int] = None):
        """
        Initialize LLM predictor.
        
        Args:
            api_key: OpenAI API key (if None, reads from OPENAI_API_KEY env var)
            model: OpenAI model to use (if None, uses config)
            rate_limit: Maximum requests per minute (if None, uses config)
        """
        # Load from config if not provided
        if model is None:
            model = get_value('llm', 'model', 'gpt-3.5-turbo')
        if rate_limit is None:
            rate_limit = get_value('llm', 'rate_limit', 60)
        
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        if not self.api_key:
            raise ValueError("OpenAI API key not provided. Set OPENAI_API_KEY environment variable.")
        
        self.client = OpenAI(api_key=self.api_key)
        self.model = model
        self.rate_limit = rate_limit
        self.min_interval = 60.0 / rate_limit  # Minimum seconds between requests
        self.last_request_time = 0
    
    def _rate_limit(self):
        """Enforce rate limiting."""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        if time_since_last < self.min_interval:
            sleep_time = self.min_interval - time_since_last
            time.sleep(sleep_time)
        
        self.last_request_time = time.time()
    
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
        student_type_desc = student_type if student_type and student_type != 'nan' else 'average'
        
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
        """
        Predict completion time using LLM.
        
        Args:
            student_id: Student identifier
            grade_level: Grade level
            student_type: Student type (can be None)
            task_type: Type of task
            difficulty: Difficulty level
            tokens: Task description
            device_type: Device type
            time_of_day: Time of day
        
        Returns:
            Predicted time in minutes
        """
        # Enforce rate limiting
        self._rate_limit()
        
        # Create prompt
        prompt = self._create_prompt(
            student_id, grade_level, student_type or 'average',
            task_type, difficulty, tokens, device_type, time_of_day
        )
        
        try:
            # Get config values
            temperature = get_value('llm', 'temperature', 0.3)
            max_tokens = get_value('llm', 'max_tokens', 10)
            
            # Call OpenAI API
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert at estimating how long students take to complete educational assignments. Always respond with only a number."},
                    {"role": "user", "content": prompt}
                ],
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            response_text = response.choices[0].message.content.strip()
            predicted_time = self._parse_response(response_text)
            
            return predicted_time
        
        except Exception as e:
            print(f"Error calling OpenAI API: {e}")
            # Return a default estimate on error
            return 15.0
    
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
    
    predictor = LLMPredictor()
    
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

