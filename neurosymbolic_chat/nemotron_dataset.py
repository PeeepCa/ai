"""
Nemotron dataset loader for training
Loads Nvidia Nemotron Post-Training Dataset v2 (code and math splits)
"""
import torch
from torch.utils.data import Dataset
from typing import List, Dict, Tuple
from datasets import load_dataset
from utils import encode_text, build_vocab


def load_nemotron_dataset(splits: List[str] = None, use_auth_token: bool = True) -> List[Tuple[str, str]]:
    """
    Load Nemotron dataset and convert to conversation pairs
    
    Args:
        splits: List of splits to load (e.g., ["code", "math"])
        use_auth_token: Whether to use HuggingFace authentication token
    
    Returns:
        List of (input, response) conversation pairs
    
    Note:
        The Nemotron dataset is gated and requires authentication.
        You need to:
        1. Create a HuggingFace account at https://huggingface.co
        2. Request access to the dataset at https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2
        3. Generate an access token at https://huggingface.co/settings/tokens
        4. Login using: huggingface-cli login
    """
    if splits is None:
        splits = ["code", "math"]
    
    print(f"Loading Nemotron dataset splits: {splits}")
    print("Note: This dataset is gated and requires HuggingFace authentication.")
    
    try:
        # Load the dataset
        ds = load_dataset(
            "nvidia/Nemotron-Post-Training-Dataset-v2",
            "default",
            split=splits,
            token=use_auth_token
        )
    except Exception as e:
        error_msg = str(e)
        if "gated" in error_msg.lower() or "authentication" in error_msg.lower():
            print("\n" + "="*70)
            print("ERROR: Authentication required for Nemotron dataset")
            print("="*70)
            print("\nTo access this dataset, you need to:")
            print("1. Create a HuggingFace account: https://huggingface.co")
            print("2. Request access: https://huggingface.co/datasets/nvidia/Nemotron-Post-Training-Dataset-v2")
            print("3. Generate token: https://huggingface.co/settings/tokens")
            print("4. Login via CLI: huggingface-cli login")
            print("\nAlternatively, install huggingface-hub and run:")
            print("  pip install huggingface-hub")
            print("  huggingface-cli login")
            print("="*70 + "\n")
        raise
    
    conversations = []
    
    # Process each split
    for split_data in ds:
        print(f"Processing split with {len(split_data)} samples...")
        
        for item in split_data:
            # Nemotron dataset format typically has 'conversations' or 'messages' field
            # Each conversation is a list of messages with 'role' and 'content'
            if 'conversations' in item:
                messages = item['conversations']
            elif 'messages' in item:
                messages = item['messages']
            else:
                # Try to find the conversation field
                for key in item.keys():
                    if isinstance(item[key], list) and len(item[key]) > 0:
                        if isinstance(item[key][0], dict) and 'role' in item[key][0]:
                            messages = item[key]
                            break
                else:
                    continue
            
            # Extract user-assistant pairs
            user_msg = None
            for msg in messages:
                role = msg.get('role', msg.get('from', '')).lower()
                content = msg.get('content', msg.get('value', ''))
                
                if role in ['user', 'human']:
                    user_msg = content
                elif role in ['assistant', 'gpt', 'bot'] and user_msg:
                    conversations.append((user_msg, content))
                    user_msg = None  # Reset for next pair
    
    print(f"Loaded {len(conversations)} conversation pairs from Nemotron dataset")
    return conversations


def build_vocab_from_nemotron(
    splits: List[str] = None,
    max_size: int = 10000,
    sample_size: int = None
) -> Dict[str, int]:
    """
    Build vocabulary from Nemotron dataset
    
    Args:
        splits: List of splits to load
        max_size: Maximum vocabulary size
        sample_size: Optional limit on number of conversations to use
    
    Returns:
        Vocabulary dictionary mapping tokens to indices
    """
    conversations = load_nemotron_dataset(splits)
    
    # Optionally sample for faster vocab building
    if sample_size and len(conversations) > sample_size:
        import random
        conversations = random.sample(conversations, sample_size)
        print(f"Sampling {sample_size} conversations for vocabulary building")
    
    # Extract all texts
    texts = []
    for user_input, response in conversations:
        texts.append(user_input)
        texts.append(response)
    
    # Build vocabulary
    print(f"Building vocabulary from {len(texts)} texts...")
    vocab = build_vocab(texts, max_size)
    print(f"Vocabulary size: {len(vocab)}")
    
    return vocab


def get_nemotron_statistics(splits: List[str] = None) -> Dict[str, any]:
    """
    Get statistics about the Nemotron dataset
    
    Args:
        splits: List of splits to analyze
    
    Returns:
        Dictionary with dataset statistics
    """
    conversations = load_nemotron_dataset(splits)
    
    total_pairs = len(conversations)
    input_lengths = []
    response_lengths = []
    
    for user_input, response in conversations:
        input_lengths.append(len(user_input.split()))
        response_lengths.append(len(response.split()))
    
    return {
        "total_pairs": total_pairs,
        "avg_input_words": sum(input_lengths) / len(input_lengths) if input_lengths else 0,
        "avg_response_words": sum(response_lengths) / len(response_lengths) if response_lengths else 0,
        "max_input_words": max(input_lengths) if input_lengths else 0,
        "max_response_words": max(response_lengths) if response_lengths else 0,
        "min_input_words": min(input_lengths) if input_lengths else 0,
        "min_response_words": min(response_lengths) if response_lengths else 0,
    }


def create_nemotron_dataset(
    vocab: Dict[str, int],
    splits: List[str] = None,
    max_length: int = 256,
    max_samples: int = None
):
    """
    Create a ConversationDataset from Nemotron data
    
    Args:
        vocab: Vocabulary dictionary
        splits: List of splits to load
        max_length: Maximum sequence length
        max_samples: Optional limit on number of samples
    
    Returns:
        ConversationDataset instance
    """
    from dataset import ConversationDataset
    
    conversations = load_nemotron_dataset(splits)
    
    # Optionally limit samples
    if max_samples and len(conversations) > max_samples:
        import random
        conversations = random.sample(conversations, max_samples)
        print(f"Limited to {max_samples} samples")
    
    return ConversationDataset(conversations, vocab, max_length)
