# Intel NPU Support Guide

## Overview

Intel NPUs (Neural Processing Units) are specialized hardware accelerators found in Intel Core Ultra processors. They are optimized for **AI inference**, not training.

## Current Support

### Training (Current Scripts)
- **CUDA (NVIDIA GPU)**: ✅ Fully supported - Best for training
- **MPS (Apple Silicon)**: ✅ Fully supported - Good for M-series Macs
- **CPU**: ✅ Fully supported - Fallback option
- **Intel NPU**: ❌ Not used for training (NPUs are inference-only)

### Inference (After Training)
- **Intel NPU**: ✅ Supported via OpenVINO

## Using Intel NPU for Inference

After training your model, you can use Intel NPU for faster inference:

### 1. Install OpenVINO
```bash
pip install openvino openvino-dev
```

### 2. Convert PyTorch Model to OpenVINO
```python
import openvino as ov
import torch
from model import TransformerModel
from config import ModelConfig

# Load your trained model
model_config = ModelConfig(vocab_size=30000)
model = TransformerModel(model_config)
checkpoint = torch.load("checkpoints/best_model.pt")
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# Create example input
example_input = torch.randint(0, 30000, (1, 128))

# Convert to OpenVINO IR format
ov_model = ov.convert_model(model, example_input=example_input)

# Save the model
ov.save_model(ov_model, "model_openvino.xml")
```

### 3. Run Inference on Intel NPU
```python
import openvino as ov

# Initialize OpenVINO Runtime
core = ov.Core()

# Load model
model = core.read_model("model_openvino.xml")

# Compile for NPU
compiled_model = core.compile_model(model, "NPU")

# Run inference
input_data = ... # Your input tensor
result = compiled_model(input_data)
```

## Performance Comparison

| Device | Training | Inference | Best For |
|--------|----------|-----------|----------|
| NVIDIA GPU (CUDA) | ✅ Excellent | ✅ Excellent | Large models, fast training |
| Apple Silicon (MPS) | ✅ Good | ✅ Good | M-series Macs |
| Intel NPU | ❌ Not supported | ✅ Excellent | Inference on Intel Core Ultra |
| CPU | ✅ Slow | ⚠️ Slow | Fallback, testing |

## Recommended Workflow

1. **Train** on CUDA/MPS/CPU using current scripts
2. **Convert** trained model to OpenVINO format
3. **Deploy** for inference on Intel NPU for best performance

## Requirements for Intel NPU

- Intel Core Ultra processor (or newer with NPU)
- Windows 11 or Ubuntu 22.04+ with kernel 6.6+
- Latest Intel NPU drivers
- OpenVINO 2024.0 or later

## Future Enhancements

If you want to add OpenVINO-based inference to your chat interface:
1. Create an `inference_openvino.py` script
2. Load the converted OpenVINO model
3. Use NPU for fast response generation

Let me know if you'd like me to create an OpenVINO inference script!
