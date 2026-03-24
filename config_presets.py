"""
Configuration presets for different training scenarios
"""

CONFIG_PRESETS = {
    "quick_test": {
        "description": "Quick test on CPU (5-10 mins)",
        "num_batches": 1,
        "actions_per_user": 50,
        "model_name": "bert-base-uncased",
        "num_epochs": 1,
        "per_device_train_batch_size": 4,
        "per_device_eval_batch_size": 4,
        "learning_rate": 5e-5,
        "warmup_steps": 100,
        "device": "cpu",
        "fp16": False,
        "gradient_accumulation_steps": 1,
    },
    
    "medium_cpu": {
        "description": "Medium training on CPU (30-60 mins)",
        "num_batches": 1,
        "actions_per_user": 100,
        "model_name": "bert-base-uncased",
        "num_epochs": 3,
        "per_device_train_batch_size": 4,
        "per_device_eval_batch_size": 4,
        "learning_rate": 5e-5,
        "warmup_steps": 200,
        "device": "cpu",
        "fp16": False,
        "gradient_accumulation_steps": 2,
    },
    
    "distilbert_cpu": {
        "description": "DistilBERT on CPU (faster, smaller)",
        "num_batches": 1,
        "actions_per_user": 100,
        "model_name": "distilbert-base-uncased",
        "num_epochs": 3,
        "per_device_train_batch_size": 8,
        "per_device_eval_batch_size": 8,
        "learning_rate": 1e-4,
        "warmup_steps": 200,
        "device": "cpu",
        "fp16": False,
        "gradient_accumulation_steps": 1,
    },
    
    "medium_gpu": {
        "description": "Medium training on single GPU (10-20 mins)",
        "num_batches": 1,
        "actions_per_user": 100,
        "model_name": "bert-base-uncased",
        "num_epochs": 3,
        "per_device_train_batch_size": 16,
        "per_device_eval_batch_size": 32,
        "learning_rate": 5e-5,
        "warmup_steps": 300,
        "device": "cuda",
        "fp16": True,
        "gradient_accumulation_steps": 1,
    },
    
    "large_gpu": {
        "description": "Large training on GPU with gradient accumulation",
        "num_batches": 5,
        "actions_per_user": 150,
        "model_name": "bert-base-uncased",
        "num_epochs": 5,
        "per_device_train_batch_size": 32,
        "per_device_eval_batch_size": 64,
        "learning_rate": 2e-5,
        "warmup_steps": 500,
        "device": "cuda",
        "fp16": True,
        "gradient_accumulation_steps": 1,
    },
    
    "production": {
        "description": "Production-ready configuration (multi-GPU)",
        "num_batches": 10,
        "actions_per_user": 200,
        "model_name": "bert-base-uncased",
        "num_epochs": 5,
        "per_device_train_batch_size": 64,
        "per_device_eval_batch_size": 128,
        "learning_rate": 2e-5,
        "warmup_steps": 1000,
        "device": "cuda",
        "fp16": True,
        "gradient_accumulation_steps": 1,
    },
}


def get_config(preset_name: str) -> dict:
    """Get configuration preset"""
    if preset_name not in CONFIG_PRESETS:
        available = ", ".join(CONFIG_PRESETS.keys())
        raise ValueError(f"Unknown preset '{preset_name}'. Available: {available}")
    
    return CONFIG_PRESETS[preset_name].copy()


def list_presets() -> None:
    """List all available presets"""
    print("\nAvailable Configuration Presets:")
    print("=" * 70)
    
    for name, config in CONFIG_PRESETS.items():
        print(f"\n{name.upper()}")
        print(f"  Description: {config['description']}")
        print(f"  Users: {config['num_batches'] * 160}")
        print(f"  Epochs: {config['num_epochs']}")
        print(f"  Device: {config['device']}")
        print(f"  FP16: {config['fp16']}")
        print(f"  Batch Size: {config['per_device_train_batch_size']}")
    
    print("\n" + "=" * 70)
    print("\nUsage: python finetune_bert.py --preset <preset_name>")


if __name__ == "__main__":
    list_presets()
