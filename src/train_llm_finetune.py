"""
Fine-tune Phi-2 model with LoRA for student assignment time prediction.
"""
import os
import sys
import json
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import load_dataset
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

# Handle imports for both module and script execution
try:
    from .config_loader import get_config, get_value
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.config_loader import get_config, get_value


def load_finetuning_dataset(train_path, val_path):
    """
    Load JSONL dataset for fine-tuning.
    
    Args:
        train_path: Path to training JSONL file
        val_path: Path to validation JSONL file
    
    Returns:
        Hugging Face dataset with train and validation splits
    """
    # Load JSONL files
    data_files = {
        "train": train_path,
        "validation": val_path
    }
    dataset = load_dataset("json", data_files=data_files)
    return dataset


def tokenize_function(examples, tokenizer, max_length=512):
    """
    Tokenize examples for training.
    Combines instruction and output, then tokenizes.
    """
    # Format prompts: instruction + output
    texts = []
    for i in range(len(examples["instruction"])):
        instruction = examples["instruction"][i]
        output = examples["output"][i]
        text = f"{instruction}\n{output}"
        texts.append(text)
    
    # Tokenize
    tokenized = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors=None  # Return as lists, not tensors (Trainer handles conversion)
    )
    
    # For causal LM, labels are the same as input_ids
    tokenized["labels"] = tokenized["input_ids"].copy()
    
    return tokenized


def compute_metrics(eval_pred):
    """
    Compute MAE and MAPE for evaluation during training.
    Note: This is approximate since we're working with tokenized outputs.
    """
    predictions, labels = eval_pred
    
    # Decode predictions and labels to get numeric values
    # This is simplified - in practice, we'd need to decode and parse
    # For now, return dummy metrics (actual evaluation done separately)
    return {
        "mae": 0.0,  # Placeholder
        "mape": 0.0  # Placeholder
    }


def train_phi2_lora(train_path=None, val_path=None, output_dir=None):
    """
    Fine-tune Phi-2 model with LoRA.
    
    Args:
        train_path: Path to training JSONL file
        val_path: Path to validation JSONL file
        output_dir: Directory to save fine-tuned model
    """
    # Get config values
    cfg = get_config('llm_finetune')
    model_name = cfg.get('model_name', 'microsoft/phi-2')
    if output_dir is None:
        output_dir = cfg.get('model_path', 'models/phi2_lora')
    
    lora_r = cfg.get('lora_r', 8)
    lora_alpha = cfg.get('lora_alpha', 16)
    batch_size = cfg.get('batch_size', 4)
    learning_rate = cfg.get('learning_rate', 2.0e-4)
    num_epochs = cfg.get('num_epochs', 3)
    
    # Handle default paths
    if train_path is None or val_path is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        default_data_dir = os.path.join(project_root, 'data/finetuning')
        if train_path is None:
            train_path = os.path.join(default_data_dir, 'train.jsonl')
        if val_path is None:
            val_path = os.path.join(default_data_dir, 'val.jsonl')
    
    # Ensure output directory is absolute
    if not os.path.isabs(output_dir):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)
        output_dir = os.path.join(project_root, output_dir)
    
    print(f"Loading model: {model_name}")
    print(f"Output directory: {output_dir}")
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model
    device_map = "auto" if torch.cuda.is_available() else None
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map=device_map,
        trust_remote_code=True
    )
    
    # Configure LoRA
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "dense"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    # Apply LoRA
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # Load dataset
    print(f"\nLoading dataset...")
    print(f"  Train: {train_path}")
    print(f"  Validation: {val_path}")
    
    dataset = load_finetuning_dataset(train_path, val_path)
    
    # Tokenize dataset
    print("\nTokenizing dataset...")
    def tokenize_wrapper(examples):
        return tokenize_function(examples, tokenizer, max_length=512)
    
    tokenized_dataset = dataset.map(
        tokenize_wrapper,
        batched=True,
        remove_columns=dataset["train"].column_names
    )
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False  # Causal LM, not masked LM
    )
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        overwrite_output_dir=True,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=2,
        learning_rate=learning_rate,
        fp16=torch.cuda.is_available(),
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to="none"  # Disable wandb/tensorboard
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        data_collator=data_collator,
        compute_metrics=compute_metrics
    )
    
    # Train
    print("\nStarting training...")
    trainer.train()
    
    # Save model
    print(f"\nSaving model to {output_dir}")
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)
    
    print("\n✓ Fine-tuning complete!")
    return output_dir


if __name__ == "__main__":
    train_phi2_lora()

