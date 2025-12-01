# Nemotron Dataset Setup Instructions

The Nvidia Nemotron Post-Training Dataset v2 is a **gated dataset** that requires authentication to access.

## Setup Steps

### 1. Create HuggingFace Account
- Go to [https://huggingface.co](https://huggingface.co) and create an account

### 2. Request Dataset Access
- Visit the dataset page: [https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2](https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2)
- Click "Request Access" and wait for approval (usually instant)

### 3. Generate Access Token
- Go to [https://huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
- Click "New token"
- Give it a name (e.g., "nemotron-access")
- Select "Read" permissions
- Copy the generated token

### 4. Authenticate
Install the HuggingFace CLI:
```bash
pip install huggingface-hub
```

Login with your token:
```bash
huggingface-cli login
```

Paste your token when prompted.

## Usage

Once authenticated, you can use the Nemotron dataset:

### Test Dataset Loading
```bash
python test_nemotron.py
```

### Train with Nemotron Dataset
```bash
# Full training
python train.py --dataset nemotron --epochs 10

# Test mode with limited samples
python train.py --dataset nemotron --test-mode --max-samples 100

# Use only code split
python train.py --dataset nemotron --nemotron-splits code

# Use both code and math splits (default)
python train.py --dataset nemotron --nemotron-splits code math
```

## Dataset Information

The Nemotron Post-Training Dataset v2 contains high-quality supervised fine-tuning (SFT) data:
- **Code split**: Programming and coding tasks
- **Math split**: Mathematical reasoning and problem-solving

This dataset will significantly improve your model's capabilities in code generation and mathematical reasoning.

## Configuration for Large Datasets

The `config.py` has been optimized for large datasets like Nemotron-CC-v2:

### Model Configuration
- **vocab_size**: 30,000 (increased from 5,000)
- **max_seq_length**: 512 (increased from 128)
- **d_model**: 128 (optimized for M-series chips)

### Training Configuration
- **batch_size**: 8 (reduced for memory efficiency)
- **gradient_accumulation_steps**: 4 (effective batch size of 32)
- **streaming**: Enabled by default for large datasets

### Data Configuration (New)
The new `DataConfig` class provides:
- **use_streaming**: True (essential for datasets that don't fit in memory)
- **max_samples_vocab**: 10,000 (samples used for vocabulary building)
- **streaming_buffer_size**: 10,000 (buffer for streaming)

### Recommended Settings by Dataset Size

#### Small Datasets (< 100MB)
```bash
python train.py --dataset nemotron --max-samples 1000 --batch-size 16
```

#### Medium Datasets (100MB - 1GB)
```bash
python train.py --dataset nemotron --streaming --batch-size 8 --gradient-accumulation-steps 4
```

#### Large Datasets (> 1GB, like Nemotron-CC-v2)
```bash
python train.py --dataset nemotron --streaming --batch-size 4 --gradient-accumulation-steps 8 --max-length 512
```

## Memory Optimization Tips

### For Apple M-series Chips
1. **Enable MPS**: The training script auto-detects MPS (Metal Performance Shaders)
2. **Monitor memory**: Use Activity Monitor to watch memory usage
3. **Adjust batch size**: If you get OOM errors, reduce `--batch-size` to 4 or 2
4. **Increase gradient accumulation**: Compensate smaller batches with `--gradient-accumulation-steps 8` or higher

### General Tips
- **Use streaming**: Always use `--streaming` for datasets > 1GB
- **Limit sequence length**: Use `--max-length 256` if 512 causes memory issues
- **Checkpoint frequently**: Large training runs can crash; checkpoints save progress
- **Start small**: Test with `--max-samples 1000` before full training

## Troubleshooting

### Out of Memory (OOM) Errors
```bash
# Reduce batch size
python train.py --dataset nemotron --batch-size 2 --gradient-accumulation-steps 16

# Reduce sequence length
python train.py --dataset nemotron --max-length 256

# Use both
python train.py --dataset nemotron --batch-size 2 --max-length 256 --gradient-accumulation-steps 16
```

### Slow Training
```bash
# Increase batch size if you have memory headroom
python train.py --dataset nemotron --batch-size 16 --gradient-accumulation-steps 2

# Reduce max-length if sequences are mostly short
python train.py --dataset nemotron --max-length 256
```

### Vocabulary Building Takes Too Long
The vocabulary is built from a sample of the dataset (default: 10,000 samples).
This is controlled in `config.py` via `DataConfig.max_samples_vocab`.

### Dataset Download Issues
If the dataset download is interrupted:
```bash
# Clear the cache and try again
rm -rf ~/.cache/huggingface/datasets/nvidia___nemotron-post-training-dataset-v2

# Or on Windows
# Remove: %USERPROFILE%\.cache\huggingface\datasets\nvidia___nemotron-post-training-dataset-v2
```

