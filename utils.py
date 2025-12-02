"""
Utility functions for the neuro-symbolic chat model
"""
import os
import json
import pickle
import logging
from typing import Dict, List, Any, Optional
import torch


def setup_logging(log_dir: str = "logs", level: int = logging.INFO) -> logging.Logger:
    """Setup logging configuration"""
    os.makedirs(log_dir, exist_ok=True)
    
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, 'training.log')),
            logging.StreamHandler()
        ]
    )
    
    return logging.getLogger(__name__)


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    path: str,
    metadata: Optional[Dict[str, Any]] = None
) -> None:
    """Save model checkpoint"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'metadata': metadata or {}
    }
    
    torch.save(checkpoint, path)
    print(f"Checkpoint saved to {path}")


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None
) -> Dict[str, Any]:
    """Load model checkpoint"""
    checkpoint = torch.load(path, map_location='cpu')
    
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"Checkpoint loaded from {path}")
    return checkpoint


def save_vocab(vocab: Dict[str, int], path: str) -> None:
    """Save vocabulary to file"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)


def load_vocab(path: str) -> Dict[str, int]:
    """Load vocabulary from file"""
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def save_knowledge_graph(kg: Any, path: str) -> None:
    """Save knowledge graph to file"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(kg, f)


def load_knowledge_graph(path: str) -> Any:
    """Load knowledge graph from file"""
    with open(path, 'rb') as f:
        return pickle.load(f)


def tokenize_simple(text: str) -> List[str]:
    """Simple tokenization (word-level)"""
    # Basic preprocessing
    text = text.lower().strip()
    
    # Simple word tokenization
    # In production, use a proper tokenizer like BPE or WordPiece
    tokens = []
    current_token = ""
    
    for char in text:
        if char.isalnum():
            current_token += char
        else:
            if current_token:
                tokens.append(current_token)
                current_token = ""
            if char.strip():  # Keep punctuation
                tokens.append(char)
    
    if current_token:
        tokens.append(current_token)
    
    return tokens


def build_vocab(texts: List[str], max_size: int = 5000) -> Dict[str, int]:
    """Build vocabulary from texts"""
    from collections import Counter
    
    # Special tokens
    vocab = {
        "<PAD>": 0,
        "<SOS>": 1,
        "<EOS>": 2,
        "<UNK>": 3
    }
    
    # Count token frequencies
    token_counts = Counter()
    for text in texts:
        tokens = tokenize_simple(text)
        token_counts.update(tokens)
    
    # Add most common tokens
    for token, _ in token_counts.most_common(max_size - len(vocab)):
        if token not in vocab:
            vocab[token] = len(vocab)
    
    return vocab


def encode_text(
    text: str,
    vocab: Dict[str, int],
    max_length: Optional[int] = None,
    add_special_tokens: bool = True
) -> List[int]:
    """Encode text to token IDs"""
    tokens = tokenize_simple(text)
    
    # Convert to IDs
    token_ids = []
    
    if add_special_tokens:
        token_ids.append(vocab["<SOS>"])
    
    for token in tokens:
        token_ids.append(vocab.get(token, vocab["<UNK>"]))
    
    if add_special_tokens:
        token_ids.append(vocab["<EOS>"])
    
    # Pad or truncate
    if max_length is not None:
        if len(token_ids) < max_length:
            token_ids.extend([vocab["<PAD>"]] * (max_length - len(token_ids)))
        else:
            token_ids = token_ids[:max_length]
    
    return token_ids


def decode_text(token_ids: List[int], vocab: Dict[str, int]) -> str:
    """Decode token IDs to text"""
    # Create reverse vocabulary
    id_to_token = {v: k for k, v in vocab.items()}
    
    # Decode tokens
    tokens = []
    for token_id in token_ids:
        token = id_to_token.get(token_id, "<UNK>")
        
        # Skip special tokens
        if token in ["<PAD>", "<SOS>", "<EOS>"]:
            continue
        
        tokens.append(token)
    
    # Join tokens (simple approach)
    text = ""
    for i, token in enumerate(tokens):
        if token.isalnum() and i > 0 and tokens[i-1].isalnum():
            text += " " + token
        else:
            text += token
    
    return text.strip()


def get_device() -> torch.device:
    """Get the best available device for training
    
    Priority:
    1. CUDA (NVIDIA GPU) - Best for training
    2. MPS (Apple Silicon) - Good for training on M-series
    3. CPU - Fallback
    
    Note: Intel NPUs are optimized for inference, not training.
    For inference with Intel NPU, use OpenVINO after training.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using CUDA GPU: {torch.cuda.get_device_name(0)}")
        return device
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("Using Apple Silicon (MPS)")
        return device
    else:
        device = torch.device("cpu")
        print("Using CPU (Note: Intel NPU support available via OpenVINO for inference)")
        return device


def count_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters in model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_number(num: int) -> str:
    """Format large numbers with K/M/B suffixes"""
    if num >= 1_000_000_000:
        return f"{num / 1_000_000_000:.2f}B"
    elif num >= 1_000_000:
        return f"{num / 1_000_000:.2f}M"
    elif num >= 1_000:
        return f"{num / 1_000:.2f}K"
    else:
        return str(num)


class AverageMeter:
    """Compute and store the average and current value"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count
