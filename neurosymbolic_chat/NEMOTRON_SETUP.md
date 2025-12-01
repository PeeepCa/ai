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
