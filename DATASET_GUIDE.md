# Dataset Guide

This guide covers all available datasets for training your neuro-symbolic chat model.

## Available Datasets

### 1. TinyStories (Recommended for Pretraining)
- **Dataset**: `roneneldan/TinyStories`
- **Size**: ~2.1M short stories
- **Vocabulary**: Limited (3-4 year old level)
- **Use Case**: Pretraining to learn basic language patterns
- **Authentication**: Not required
- **Memory**: Low (perfect for M-series chips)

### 2. OpenHermes-2.5 (Recommended for Instruction Tuning)
- **Dataset**: `teknium/OpenHermes-2.5`
- **Size**: ~1M conversations
- **Format**: ShareGPT multi-turn conversations
- **Use Case**: Instruction tuning for chat capabilities
- **Authentication**: Not required
- **Memory**: Moderate

### 3. Sample (Built-in)
- **Size**: 20 conversation pairs
- **Use Case**: Testing and development
- **Authentication**: Not required
- **Memory**: Minimal

## Recommended Training Workflow

### Two-Stage Training (Best Results)

**Stage 1: Pretraining with TinyStories**
```bash
# Optimized for 8GB MacBook Pro (recommended - ultra-stable LR)
python train.py --dataset tinystories --epochs 10 --streaming \
  --batch-size 4 --gradient-accumulation-steps 8 \
  --max-length 256 --lr 0.00002 \
  --early-stopping-patience 2 --use-lr-scheduler

# Without early stopping (if you want to train for exact number of epochs)
python train.py --dataset tinystories --epochs 5 --streaming \
  --batch-size 4 --gradient-accumulation-steps 8 \
  --max-length 256 --lr 0.00002

# Quick test
python train.py --dataset tinystories --max-samples 1000 --epochs 1 \
  --batch-size 4 --max-length 256 --lr 0.00002
```

**Stage 2: Instruction Tuning with OpenHermes**
```bash
# Optimized for 8GB MacBook Pro (recommended - ultra-stable LR)
python train.py --dataset openhermes --epochs 5 --streaming \
  --batch-size 4 --gradient-accumulation-steps 8 \
  --max-length 256 --resume-from checkpoints/final_model.pt \
  --lr 0.00001 --early-stopping-patience 2 --use-lr-scheduler

# Without early stopping (if you want to train for exact number of epochs)
python train.py --dataset openhermes --epochs 3 --streaming \
  --batch-size 4 --gradient-accumulation-steps 8 \
  --max-length 256 --resume-from checkpoints/final_model.pt --lr 0.00001

# Quick test
python train.py --dataset openhermes --max-samples 1000 --epochs 1 \
  --batch-size 4 --max-length 256 --resume-from checkpoints/final_model.pt --lr 0.00001
```

> **Note**: The `--resume-from` argument loads the pretrained model from Stage 1. This is the recommended approach for best results!

### Single-Stage Training

**Just Instruction Tuning (Faster)**
```bash
# With early stopping and LR scheduler (recommended)
python train.py --dataset openhermes --epochs 10 --streaming \
  --batch-size 8 --lr 0.00005 --early-stopping-patience 2 --use-lr-scheduler

# Without early stopping
python train.py --dataset openhermes --epochs 5 --streaming \
  --batch-size 8 --lr 0.00005
```

**Just Pretraining (Language Modeling)**
```bash
# With early stopping and LR scheduler (recommended)
python train.py --dataset tinystories --epochs 15 --streaming \
  --batch-size 8 --lr 0.00005 --early-stopping-patience 2 --use-lr-scheduler

# Without early stopping
python train.py --dataset tinystories --epochs 10 --streaming \
  --batch-size 8 --lr 0.00005
```

## Dataset Comparison

| Dataset | Size | Auth Required | Memory | Best For | Training Time* |
|---------|------|---------------|--------|----------|----------------|
| Sample | 20 pairs | No | Minimal | Testing | < 1 min |
| TinyStories | 2.1M stories | No | Low | Pretraining | 2-4 hours |
| OpenHermes | 1M convos | No | Moderate | Chat tuning | 3-5 hours |
| Nemotron | 10B+ tokens | Yes | Very High | Advanced | 20+ hours |

*Estimated on Apple M1/M2 with recommended settings

## Command-Line Arguments

### Dataset Selection
```bash
--dataset [sample|tinystories|openhermes|nemotron]
```

### Common Options
```bash
--epochs 5                          # Number of training epochs
--batch-size 8                      # Batch size (reduce if OOM)
--gradient-accumulation-steps 4     # Effective batch size = batch-size * this
--streaming                         # Enable streaming (recommended for large datasets)
--max-samples 1000                  # Limit samples (for testing)
--max-length 512                    # Maximum sequence length
--lr 0.00005                        # Learning rate (default: 0.0001, use lower for stability)
--resume-from checkpoints/final_model.pt  # Load pretrained checkpoint (for two-stage training)
--early-stopping-patience 2         # Stop training after N epochs without improvement (default: 3)
--use-lr-scheduler                  # Enable learning rate reduction on plateau
```

## Memory Optimization

### For Limited Memory (8GB RAM)
```bash
python train.py --dataset tinystories --streaming --batch-size 4 --gradient-accumulation-steps 8 --max-length 256
```

### For Moderate Memory (16GB RAM)
```bash
python train.py --dataset openhermes --streaming --batch-size 8 --gradient-accumulation-steps 4 --max-length 512
```

### For High Memory (32GB+ RAM)
```bash
python train.py --dataset openhermes --batch-size 16 --gradient-accumulation-steps 2 --max-length 512
```

## Preventing Overtraining

### Signs of Overtraining
- Training loss drops below 1.0 very quickly
- Model memorizes training data instead of learning patterns
- Poor generalization to new inputs

### Recommended Settings
```bash
# Enable early stopping (stops after 2 epochs without improvement)
python train.py --dataset tinystories --epochs 10 --streaming --early-stopping-patience 2

# Add learning rate scheduler (reduces LR when loss plateaus)
python train.py --dataset tinystories --epochs 10 --streaming --use-lr-scheduler

# Combine both with lower learning rate (Best for preventing rapid loss drops)
python train.py --dataset tinystories --epochs 10 --streaming \
  --early-stopping-patience 2 --use-lr-scheduler --lr 0.00005
```

### Tips
1. **Lower Learning Rate**: Use `--lr 0.00005` (or lower) if loss drops too fast in epoch 1
2. **Use Early Stopping**: Set `--early-stopping-patience 2` to stop quickly when improvement halts
3. **Enable LR Scheduler**: Use `--use-lr-scheduler` to fine-tune convergence
4. **Reduce Epochs**: Start with fewer epochs (3-5) if unsure
4. **Monitor Loss**: Loss below 1.0 is often a sign of overfitting on small datasets
5. **Use More Data**: Larger datasets (TinyStories, OpenHermes) reduce overfitting risk

## Troubleshooting

### Out of Memory (OOM)
1. Enable streaming: `--streaming`
2. Reduce batch size: `--batch-size 2`
3. Reduce sequence length: `--max-length 256`
4. Increase gradient accumulation: `--gradient-accumulation-steps 16`

### Slow Training
1. Increase batch size if you have memory: `--batch-size 16`
2. Reduce max-length if sequences are short: `--max-length 256`
3. Use fewer samples for testing: `--max-samples 10000`

### Overtraining (Loss Below 1.0)
1. Reduce learning rate: `--lr 0.00005` or lower
2. Enable early stopping with low patience: `--early-stopping-patience 2`
3. Use learning rate scheduler: `--use-lr-scheduler`
4. Reduce number of epochs: `--epochs 3`
5. Use a larger dataset (TinyStories or OpenHermes)
6. The model already has dropout (0.1) to help prevent overfitting

### macOS Multiprocessing Error (Pickle Error)
If you see `TypeError: cannot pickle 'generator' object` on macOS:
- This is **already fixed** in `train.py` - streaming datasets automatically use `num_workers=0`
- The fix prevents multiprocessing issues with generators on macOS
- Training will work correctly, just with single-process data loading
- No action needed from you!

### Dataset Download Issues
```bash
# Clear HuggingFace cache (Windows)
Remove-Item -Recurse -Force $env:USERPROFILE\.cache\huggingface\datasets

# Clear HuggingFace cache (Linux/Mac)
rm -rf ~/.cache/huggingface/datasets
```

## Expected Results

### After Pretraining (TinyStories)
- Model learns basic grammar and sentence structure
- Can generate simple, coherent sentences
- Loss should decrease to ~2.0-3.0
- With early stopping: Training typically stops after 5-8 epochs

### After Instruction Tuning (OpenHermes)
- Model learns to follow instructions
- Can engage in conversations
- Loss should decrease to ~1.5-2.5
- With early stopping: Training typically stops after 3-5 epochs

### Combined Training
- Best overall performance
- Strong language understanding + chat capabilities
- Recommended for production use
- Total training time: 3-6 hours on M1/M2 (with early stopping)
