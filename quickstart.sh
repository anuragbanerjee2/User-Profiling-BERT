#!/bin/bash
# Quick start script for user profiling fine-tuning pipeline

set -e

echo "========================================================================"
echo "User Profiling - BERT Fine-tuning Quick Start"
echo "========================================================================"

# Check Python
if ! command -v python &> /dev/null; then
    echo "Error: Python not found. Please install Python 3.8+"
    exit 1
fi

echo ""
echo "Step 1: Creating virtual environment..."
if [ ! -d "venv" ]; then
    python -m venv venv
    echo "✓ Virtual environment created"
else
    echo "✓ Virtual environment already exists"
fi

echo ""
echo "Step 2: Activating virtual environment..."
source venv/bin/activate || . venv/Scripts/activate
echo "✓ Virtual environment activated"

echo ""
echo "Step 3: Installing dependencies..."
pip install -q -r requirements.txt
echo "✓ Dependencies installed"

echo ""
echo "Step 4: Generating user activity data..."
if [ ! -f "user_activities.json" ]; then
    python generate_data.py \
        --num_batches 1 \
        --actions_per_user 100 \
        --output user_activities.json
    echo "✓ User activity data generated"
else
    echo "✓ User activity data already exists"
fi

echo ""
echo "Step 5: Starting BERT fine-tuning..."
echo "========================================================================"
python finetune_bert.py \
    --data_path user_activities.json \
    --model_name bert-base-uncased \
    --output_dir ./bert_finetuned \
    --num_epochs 3 \
    --batch_size 8 \
    --learning_rate 5e-5 \
    --device auto

echo ""
echo "========================================================================"
echo "✓ Fine-tuning completed successfully!"
echo "========================================================================"
echo ""
echo "Next steps:"
echo "1. Check the fine-tuned model in: ./bert_finetuned/"
echo "2. Use the model for inference in your application"
echo "3. Customize with your own action types and user profiles"
echo ""
