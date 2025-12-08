"""
Prepare dataset for fine-tuning Phi-2 model with LoRA.

Converts the CSV dataset into JSONL format suitable for fine-tuning.
"""
import os
import json
import sys
import pandas as pd
from sklearn.model_selection import train_test_split

# Handle imports for both module and script execution
try:
    from .data_preprocessing import load_data
    from .config_loader import get_value
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.data_preprocessing import load_data
    from src.config_loader import get_value


def create_prompt(student_id: str, grade_level: int, student_type: str,
                  task_type: str, difficulty: int, tokens: str, 
                  device_type: str, time_of_day: str) -> str:
    """
    Create a natural language prompt for fine-tuning.
    Same format as used in llm_predictor.py.
    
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


def prepare_finetuning_data(data_path=None, output_dir="data/finetuning"):
    """
    Prepare dataset for fine-tuning in JSONL format.
    
    Args:
        data_path: Path to CSV dataset (if None, uses config default)
        output_dir: Directory to save JSONL files
    
    Returns:
        Tuple of (train_path, val_path) file paths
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
    print(f"Loaded {len(df)} samples from {data_path}")
    
    # Get split parameters from config
    test_size = get_value('data', 'test_size', 0.15)
    val_size = get_value('data', 'val_size', 0.15)
    random_state = get_value('data', 'random_state', 42)
    
    # Split train+val vs test (we'll use train+val for fine-tuning)
    df_temp, df_test = train_test_split(
        df, test_size=test_size, random_state=random_state
    )
    
    # Split train vs val
    val_size_adjusted = val_size / (1 - test_size)
    df_train, df_val = train_test_split(
        df_temp, test_size=val_size_adjusted, random_state=random_state
    )
    
    print(f"Train set: {len(df_train)} samples")
    print(f"Validation set: {len(df_val)} samples")
    print(f"Test set: {len(df_test)} samples (not used for fine-tuning)")
    
    # Create output directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(project_root, output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    # Convert to JSONL format
    def convert_to_jsonl(df_split, split_name):
        output_path = os.path.join(output_dir, f"{split_name}.jsonl")
        with open(output_path, 'w', encoding='utf-8') as f:
            for idx, row in df_split.iterrows():
                # Create prompt
                prompt = create_prompt(
                    student_id=row.get('student_id', ''),
                    grade_level=row.get('grade_level'),
                    student_type=row.get('student_type'),
                    task_type=row.get('task_type'),
                    difficulty=row.get('difficulty'),
                    tokens=row.get('tokens', ''),
                    device_type=row.get('device_type'),
                    time_of_day=row.get('time_of_day')
                )
                
                # Format for Phi-2 fine-tuning
                # Using instruction-output format compatible with Phi-2
                example = {
                    "instruction": prompt,
                    "output": str(row['time_spent_minutes']),
                    "input": ""
                }
                
                f.write(json.dumps(example, ensure_ascii=False) + '\n')
        
        print(f"Saved {split_name} set to {output_path} ({len(df_split)} examples)")
        return output_path
    
    # Convert train and validation sets
    train_path = convert_to_jsonl(df_train, "train")
    val_path = convert_to_jsonl(df_val, "val")
    
    return train_path, val_path


if __name__ == "__main__":
    train_path, val_path = prepare_finetuning_data()
    print(f"\n✓ Dataset preparation complete!")
    print(f"  Train: {train_path}")
    print(f"  Validation: {val_path}")

