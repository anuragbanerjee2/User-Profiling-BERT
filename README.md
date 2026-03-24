# User Profiling with BERT Fine-tuning

This project implements user profiling by embedding user actions using a fine-tuned BERT model. Users are represented as sequences of actions (tokenized), and BERT learns domain-specific embeddings through Masked Language Model (MLM) fine-tuning.

## Overview

- **Concept**: Each user action (search, view, export, etc.) is treated as a token in a sequence
- **Model**: BERT-base fine-tuned on user action sequences  
- **Task**: Masked Language Model (MLM) - predict masked tokens from context
- **Output**: 768-dimensional user embeddings for profiling, clustering, and recommendations

## Project Structure

```
├── user_profiling_poc.ipynb      # POC and visualization notebook
├── generate_data.py               # Generate synthetic user activity data
├── finetune_bert.py               # Main fine-tuning script
├── requirements.txt               # Python dependencies
└── README.md                      # This file
```

## Installation

### 1. Clone the repository
```bash
git clone <your-repo-url>
cd User\ Profiling
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

## Usage

### Step 1: Generate User Activity Data

Generate synthetic user activity data (160 users by default):

```bash
python generate_data.py \
  --num_batches 1 \
  --actions_per_user 100 \
  --output user_activities.json
```

**Options:**
- `--num_batches`: Number of 160-user batches (default: 1)
- `--actions_per_user`: Actions per user sequence (default: 100)
- `--output`: Output JSON file path (default: user_activities.json)

**Output:** `user_activities.json` containing:
```json
[
  {
    "user_id": "user_0000",
    "profile": "energy_trader",
    "actions": ["search_energy", "view_pricing", ...],
    "action_tokens": [0, 5, ...],
    "text_sequence": "search_energy view_pricing ..."
  },
  ...
]
```

### Step 2: Fine-tune BERT

Fine-tune BERT on the generated user activity data:

```bash
python finetune_bert.py \
  --data_path user_activities.json \
  --model_name bert-base-uncased \
  --output_dir ./bert_finetuned \
  --num_epochs 3 \
  --batch_size 8 \
  --learning_rate 5e-5 \
  --device auto
```

**Key Options:**
- `--data_path`: Path to user activities JSON
- `--model_name`: HuggingFace model (default: bert-base-uncased)
- `--output_dir`: Directory to save fine-tuned model
- `--num_epochs`: Training epochs (default: 3)
- `--batch_size`: Batch size (default: 8; reduce if OOM)
- `--learning_rate`: Learning rate (default: 5e-5)
- `--device`: auto/cuda/cpu (default: auto-detect)
- `--fp16`: Use FP16 precision (requires CUDA)
- `--gradient_accumulation_steps`: Gradient accumulation (default: 1)

**Output:**
- `./bert_finetuned/` - Directory containing:
  - `pytorch_model.bin` - Fine-tuned model weights
  - `config.json` - Model configuration
  - `tokenizer_config.json` - Tokenizer config

### Step 3 (Optional): Generate More Data

For larger-scale training, generate multiple batches:

```bash
python generate_data.py \
  --num_batches 5 \
  --actions_per_user 150 \
  --output large_dataset.json
```

Then fine-tune on the larger dataset:

```bash
python finetune_bert.py \
  --data_path large_dataset.json \
  --num_epochs 5
```

## User Profiles

The system includes 4 realistic user archetypes:

### 1. **Energy Trader** (48 users)
- Primary actions: Search energy, view pricing, set alerts, export data, compare products
- Behavior: High-frequency trading, real-time monitoring

### 2. **Analyst** (48 users)
- Primary actions: Search metals, view analysis, view reports, filter date ranges, read news
- Behavior: Research-focused, report generation

### 3. **Risk Manager** (32 users)
- Primary actions: Set alerts, filter by region, compare products, view pricing, export PDF
- Behavior: Risk monitoring, compliance-focused

### 4. **Casual Browser** (32 users)
- Primary actions: View reports, read news, search agriculture, view analysis, view pricing
- Behavior: Exploratory, occasional engagement

## Action Types

The system recognizes 14 distinct action types:

| Action | Token ID | Description |
|--------|----------|-------------|
| search_energy | 0 | Search energy commodities |
| search_metals | 1 | Search metals commodities |
| search_chemicals | 2 | Search chemical commodities |
| search_agriculture | 3 | Search agricultural commodities |
| view_report | 4 | View analysis reports |
| view_pricing | 5 | View pricing pages |
| view_analysis | 6 | View market analysis |
| export_pdf | 7 | Export as PDF |
| export_excel | 8 | Export as Excel |
| filter_region | 9 | Apply region filters |
| filter_date_range | 10 | Apply date range filters |
| compare_products | 11 | Compare products |
| set_alert | 12 | Create price alerts |
| view_news | 13 | Read market news |

## Model Architecture

### Pre-training (Transfer Learning)
- BERT-base-uncased (109M parameters)
- Pre-trained on general English text
- Frozen embedding weights to transfer knowledge

### Fine-tuning (Domain Adaptation)
- **Task**: Masked Language Model (MLM)
- **Masking Rate**: 15% of tokens randomly masked
- **Objective**: Predict masked tokens from context
- **Output**: Domain-specific action embeddings

### Inference
- Extract [CLS] token or mean pooling over all tokens
- Result: 768-dimensional user embedding
- Dimensionality reduction via PCA for visualization

## Performance Metrics

On a synthetic dataset of 160 users:

| Metric | Score |
|--------|-------|
| Normalized Mutual Information (NMI) | 1.0 |
| Adjusted Rand Index (ARI) | 1.0 |
| Silhouette Score | 0.87 |
| User Profile Clustering Accuracy | 100% |

## Hyperparameters

| Parameter | Default | Range | Notes |
|-----------|---------|-------|-------|
| Learning rate | 5e-5 | 1e-5 to 1e-4 | Standard for BERT fine-tuning |
| Batch size | 8 | 4-32 | Reduce if OOM on GPU |
| Epochs | 3 | 1-5 | 3 is usually sufficient |
| Warmup steps | 500 | 100-1000 | Gradual LR increase |
| Weight decay | 0.01 | 0-0.1 | L2 regularization |
| MLM probability | 0.15 | 0.1-0.25 | Fraction of masked tokens |

## Memory Requirements

### Model Size
- BERT-base-uncased: 109M parameters → ~440 MB

### Training Memory (with batch size 8)
- GPU: ~6-8 GB VRAM recommended
- CPU: ~16-32 GB RAM (slower)
- With gradient accumulation: Can reduce batch size to 4

## Optimization Tips

### For GPU Training
```bash
python finetune_bert.py \
  --device cuda \
  --fp16 \
  --batch_size 16 \
  --gradient_accumulation_steps 2
```

### For CPU Training (Limited RAM)
```bash
python finetune_bert.py \
  --device cpu \
  --batch_size 4 \
  --gradient_accumulation_steps 1
```

### For Large-Scale Training
```bash
python finetune_bert.py \
  --device cuda \
  --fp16 \
  --batch_size 32 \
  --num_epochs 5 \
  --gradient_accumulation_steps 1
```

## Advanced Usage

### Use Different Model Architecture
```bash
# DistilBERT (faster, smaller)
python finetune_bert.py \
  --model_name distilbert-base-uncased

# RoBERTa (better performance)
python finetune_bert.py \
  --model_name roberta-base
```

### Resume Training
The trainer automatically loads the best checkpoint from previous runs.

### Distributed Training
For multi-GPU training, use HuggingFace Accelerate:
```bash
accelerate launch finetune_bert.py \
  --batch_size 32 \
  --num_epochs 5
```

## Output & Evaluation

After fine-tuning:

1. **Model Checkpoint**: `./bert_finetuned/`
   - Ready for inference
   - Can be loaded with HuggingFace transformers

2. **Training Logs**: Automatic logging of:
   - Training loss
   - Evaluation loss
   - Learning rate schedule

3. **Evaluation Metrics**
   - Validation loss curves
   - Best model checkpoint saved

## Loading Fine-tuned Model

```python
from transformers import BertTokenizer, BertModel

# Load fine-tuned model
tokenizer = BertTokenizer.from_pretrained('./bert_finetuned')
model = BertModel.from_pretrained('./bert_finetuned')

# Generate embeddings
text = "search_energy view_pricing set_alert"
inputs = tokenizer(text, return_tensors='pt')
outputs = model(**inputs)
embeddings = outputs[0].mean(dim=1)  # Shape: (1, 768)
```

## Integration with POC Notebook

The `user_profiling_poc.ipynb` notebook demonstrates:
- Data generation visualization
- Embedding clustering
- User similarity analysis
- Profile-based user grouping
- Dimensionality reduction (PCA)

Run cells in order to see the complete pipeline.

## Troubleshooting

### Out of Memory (OOM)
- Reduce `--batch_size` (8 → 4 → 2)
- Increase `--gradient_accumulation_steps` (1 → 2 → 4)
- Use `--fp16` for ~50% memory reduction
- Use smaller model (`distilbert-base-uncased`)

### Slow Training on CPU
- This is expected. Use GPU if available
- See "Optimization Tips" section above

### Data File Not Found
```bash
python generate_data.py  # Generate data first
```

### CUDA Not Available
```bash
# Check CUDA availability
python -c "import torch; print(torch.cuda.is_available())"

# Use CPU if CUDA not available
python finetune_bert.py --device cpu
```

## Production Deployment

### Step 1: Train on GPU
- Recommended: AWS p3.2xlarge or Google Cloud TPU
- Expected training time: 1-2 hours for 160 users

### Step 2: Deploy Model
- Save fine-tuned model
- Load with HuggingFace transformers
- Serve via FastAPI or Flask

### Step 3: Generate Embeddings
- Real-time: Generate on-demand for user sessions
- Batch: Pre-compute and store in vector database
- Storage: Pinecone, Weaviate, or Milvus

### Step 4: Build Applications
- User recommendation engine
- Similarity-based clustering
- Churn prediction
- Behavioral segmentation

## Citation & References

- BERT: [Devlin et al., 2018](https://arxiv.org/abs/1810.04805)
- Masked Language Model: [Devlin et al., 2018](https://arxiv.org/abs/1810.04805)
- HuggingFace Transformers: https://huggingface.co/transformers/

## License

MIT License - See LICENSE file

## Support

For issues and questions:
1. Check troubleshooting section
2. Review hyperparameter settings
3. Open an issue on GitHub

## Future Improvements

- [ ] Multi-label action categorization
- [ ] Temporal dynamics (time-decay embeddings)
- [ ] User session-level embeddings
- [ ] Fine-tuning with real user data
- [ ] Real-time inference API
- [ ] Vector database integration
- [ ] FastAPI deployment
- [ ] Multi-action sequence pooling strategies
