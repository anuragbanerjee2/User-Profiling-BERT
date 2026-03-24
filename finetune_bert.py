"""
BERT Fine-tuning Script for User Profiling
Fine-tunes BERT using Masked Language Model (MLM) on user action sequences
"""

import os
import json
import torch
import numpy as np
from pathlib import Path
from transformers import (
    AutoTokenizer,
    AutoModel,
    BertForMaskedLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)
from datasets import Dataset
import logging

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class UserActionDataLoader:
    """Loads and prepares user action data for fine-tuning"""
    
    def __init__(self, data_path):
        self.data_path = data_path
        
    def load_data(self):
        """Load user activity data from JSON file"""
        logger.info(f"Loading data from {self.data_path}")
        with open(self.data_path, 'r') as f:
            data = json.load(f)
        logger.info(f"Loaded {len(data)} users")
        return data
    
    def prepare_texts(self, data):
        """Extract text sequences from user activities"""
        texts = [user['text_sequence'] for user in data]
        logger.info(f"Extracted {len(texts)} text sequences")
        return texts


class BertFineTuner:
    """Fine-tunes BERT model on user action sequences"""
    
    def __init__(
        self,
        model_name="bert-base-uncased",
        output_dir="./bert_finetuned",
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=5e-5,
        warmup_steps=500,
        weight_decay=0.01,
        gradient_accumulation_steps=1,
        fp16=False,
        device="auto",
    ):
        self.model_name = model_name
        self.output_dir = output_dir
        self.num_train_epochs = num_train_epochs
        self.per_device_train_batch_size = per_device_train_batch_size
        self.per_device_eval_batch_size = per_device_eval_batch_size
        self.learning_rate = learning_rate
        self.warmup_steps = warmup_steps
        self.weight_decay = weight_decay
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.fp16 = fp16
        
        # Set device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        logger.info(f"Using device: {self.device}")
        logger.info(f"CUDA available: {torch.cuda.is_available()}")
        
        # Load model and tokenizer
        logger.info(f"Loading {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = BertForMaskedLM.from_pretrained(model_name)
        self.model.to(self.device)
        
        logger.info(f"Model parameters: {sum(p.numel() for p in self.model.parameters())/1e6:.1f}M")
    
    def prepare_dataset(self, texts, test_size=0.2, max_length=512):
        """Tokenize and prepare dataset"""
        logger.info("Tokenizing texts...")
        tokenized_data = self.tokenizer(
            texts,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        
        logger.info(f"Creating dataset with {len(tokenized_data['input_ids'])} samples...")
        dataset = Dataset.from_dict({
            'input_ids': tokenized_data['input_ids'],
            'attention_mask': tokenized_data['attention_mask']
        })
        
        # Split dataset
        train_test_split = dataset.train_test_split(test_size=test_size)
        train_dataset = train_test_split['train']
        eval_dataset = train_test_split['test']
        
        logger.info(f"Train set size: {len(train_dataset)}")
        logger.info(f"Eval set size: {len(eval_dataset)}")
        
        return train_dataset, eval_dataset
    
    def train(self, train_dataset, eval_dataset, mlm_probability=0.15):
        """Fine-tune the model"""
        
        # Data collator for MLM
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm_probability=mlm_probability,
            mlm=True
        )
        
        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=self.num_train_epochs,
            per_device_train_batch_size=self.per_device_train_batch_size,
            per_device_eval_batch_size=self.per_device_eval_batch_size,
            learning_rate=self.learning_rate,
            warmup_steps=self.warmup_steps,
            weight_decay=self.weight_decay,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            logging_steps=50,
            eval_strategy="steps",
            eval_steps=100,
            save_steps=100,
            save_total_limit=2,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            fp16=self.fp16,
            seed=42,
        )
        
        # Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
        )
        
        logger.info("Starting fine-tuning...")
        print("=" * 80)
        trainer.train()
        print("=" * 80)
        
        logger.info(f"Fine-tuning completed!")
        logger.info(f"Model saved to {self.output_dir}")
        
        # Save tokenizer
        self.tokenizer.save_pretrained(self.output_dir)
        logger.info(f"Tokenizer saved to {self.output_dir}")
        
        return trainer
    
    def save_model(self, save_path):
        """Save the fine-tuned model"""
        logger.info(f"Saving model to {save_path}")
        self.model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)
        logger.info("Model saved successfully!")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Fine-tune BERT on user actions")
    parser.add_argument(
        "--data_path",
        type=str,
        default="user_activities.json",
        help="Path to user activities JSON file"
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="bert-base-uncased",
        help="Model name from HuggingFace"
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./bert_finetuned",
        help="Output directory for fine-tuned model"
    )
    parser.add_argument(
        "--num_epochs",
        type=int,
        default=3,
        help="Number of training epochs"
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Training batch size"
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=5e-5,
        help="Learning rate"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Device to use for training"
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Use FP16 precision (requires CUDA)"
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=1,
        help="Number of gradient accumulation steps"
    )
    
    args = parser.parse_args()
    
    # Check if data file exists
    if not Path(args.data_path).exists():
        logger.error(f"Data file not found: {args.data_path}")
        logger.info("Please run: python generate_data.py")
        return
    
    # Initialize fine-tuner
    fine_tuner = BertFineTuner(
        model_name=args.model_name,
        output_dir=args.output_dir,
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        fp16=args.fp16 and torch.cuda.is_available(),
        device=args.device,
    )
    
    # Load and prepare data
    data_loader = UserActionDataLoader(args.data_path)
    user_data = data_loader.load_data()
    texts = data_loader.prepare_texts(user_data)
    
    # Prepare dataset
    train_dataset, eval_dataset = fine_tuner.prepare_dataset(texts)
    
    # Fine-tune
    trainer = fine_tuner.train(train_dataset, eval_dataset)
    
    # Save final model
    final_model_path = os.path.join(args.output_dir, "final_model")
    fine_tuner.save_model(final_model_path)
    
    logger.info("✓ Fine-tuning pipeline completed successfully!")


if __name__ == "__main__":
    main()
