"""
OpenHermes dataset loader for instruction tuning
Loads teknium/OpenHermes-2.5 dataset - high-quality conversational data in ShareGPT format
"""
import torch
from torch.utils.data import Dataset
from typing import List, Dict, Tuple
from datasets import load_dataset
from utils import encode_text, build_vocab


def load_openhermes_dataset(streaming: bool = False, split: str = "train"):
    """
    Load OpenHermes-2.5 dataset
    
    Args:
        streaming: Whether to use streaming mode
        split: Dataset split to load ("train")
    
    Returns:
        Dataset or IterableDataset
    """
    try:
        dataset = load_dataset(
            "teknium/OpenHermes-2.5",
            split=split,
            streaming=streaming
        )
        return dataset
    except Exception as e:
        print(f"Error loading OpenHermes dataset: {e}")
        print("Make sure you have internet connection and the datasets library installed.")
        raise


def extract_conversations(item: Dict) -> List[Tuple[str, str]]:
    """
    Extract user-assistant conversation pairs from ShareGPT format
    
    Args:
        item: Dataset item with 'conversations' field
    
    Returns:
        List of (user_message, assistant_response) tuples
    """
    conversations = item.get('conversations', [])
    if not conversations:
        return []
    
    pairs = []
    current_user_msg = None
    
    for turn in conversations:
        role = turn.get('from', '')
        value = turn.get('value', '')
        
        if not value:
            continue
        
        # Map roles: 'human' or 'user' -> user, 'gpt' or 'assistant' -> assistant
        if role in ['human', 'user']:
            current_user_msg = value
        elif role in ['gpt', 'assistant'] and current_user_msg:
            # We have a complete pair
            pairs.append((current_user_msg, value))
            current_user_msg = None
    
    return pairs


def build_vocab_from_openhermes(
    max_size: int = 30000,
    sample_size: int = 10000
) -> Dict[str, int]:
    """
    Build vocabulary from OpenHermes dataset
    
    Args:
        max_size: Maximum vocabulary size
        sample_size: Number of conversations to use for vocab building
    
    Returns:
        Vocabulary dictionary mapping tokens to indices
    """
    print(f"Building vocabulary from {sample_size} OpenHermes samples...")
    
    # Load dataset in streaming mode for efficient sampling
    dataset = load_openhermes_dataset(streaming=True, split="train")
    
    # Collect texts from sample
    texts = []
    conversation_count = 0
    
    for item in dataset:
        if conversation_count >= sample_size:
            break
        
        # Extract conversation pairs
        pairs = extract_conversations(item)
        
        for user_msg, assistant_msg in pairs:
            texts.append(user_msg)
            texts.append(assistant_msg)
        
        conversation_count += 1
        
        if conversation_count % 1000 == 0:
            print(f"Processed {conversation_count} conversations for vocabulary...")
    
    print(f"Building vocabulary from {len(texts)} messages...")
    vocab = build_vocab(texts, max_size)
    print(f"Vocabulary built with {len(vocab)} tokens")
    
    return vocab


def get_openhermes_statistics(split: str = "train") -> Dict[str, any]:
    """
    Get statistics about the OpenHermes dataset
    
    Args:
        split: Dataset split to analyze
    
    Returns:
        Dictionary with dataset statistics
    """
    # Load a small sample to get info
    dataset = load_openhermes_dataset(streaming=True, split=split)
    
    sample_size = 1000
    total_conversations = 0
    total_pairs = 0
    message_lengths = []
    
    for i, item in enumerate(dataset):
        if i >= sample_size:
            break
        
        pairs = extract_conversations(item)
        total_conversations += 1
        total_pairs += len(pairs)
        
        for user_msg, assistant_msg in pairs:
            message_lengths.append(len(user_msg.split()))
            message_lengths.append(len(assistant_msg.split()))
    
    avg_length = sum(message_lengths) / len(message_lengths) if message_lengths else 0
    max_length = max(message_lengths) if message_lengths else 0
    avg_pairs_per_conv = total_pairs / total_conversations if total_conversations else 0
    
    return {
        "split": split,
        "sample_size": sample_size,
        "total_conversation_pairs": total_pairs,
        "avg_pairs_per_conversation": avg_pairs_per_conv,
        "avg_message_length_words": avg_length,
        "max_message_length_words": max_length
    }


def create_openhermes_dataset(
    vocab: Dict[str, int],
    split: str = "train",
    max_length: int = 512,
    max_samples: int = None,
    streaming: bool = False
):
    """
    Create a dataset from OpenHermes data
    
    Args:
        vocab: Vocabulary dictionary
        split: Dataset split to use
        max_length: Maximum sequence length
        max_samples: Maximum number of conversation pairs to use (None = all)
        streaming: Whether to use streaming mode
    
    Returns:
        ConversationDataset or IterableConversationDataset instance
    """
    from dataset import ConversationDataset, IterableConversationDataset
    
    dataset = load_openhermes_dataset(streaming=streaming, split=split)
    
    if streaming:
        # For streaming, we need to pass a callable that creates a fresh iterator for each epoch
        # This is critical because generators are exhausted after one pass
        def conversation_generator_factory():
            """Factory function that creates a fresh generator for each epoch"""
            pair_count = 0
            for item in dataset:
                if max_samples and pair_count >= max_samples:
                    break
                
                pairs = extract_conversations(item)
                
                for user_msg, assistant_msg in pairs:
                    if max_samples and pair_count >= max_samples:
                        break
                    yield (user_msg, assistant_msg)
                    pair_count += 1
        
        # Create iterable dataset with the factory function (callable)
        return IterableConversationDataset(
            dataset=conversation_generator_factory,
            vocab=vocab,
            max_length=max_length
        )
    else:
        # For non-streaming, load all conversation pairs
        pairs = []
        for i, item in enumerate(dataset):
            if max_samples and len(pairs) >= max_samples:
                break
            
            conv_pairs = extract_conversations(item)
            
            for user_msg, assistant_msg in conv_pairs:
                if max_samples and len(pairs) >= max_samples:
                    break
                pairs.append((user_msg, assistant_msg))
            
            if (i + 1) % 1000 == 0:
                print(f"Loaded {len(pairs)} conversation pairs from {i + 1} conversations...")
        
        print(f"Created dataset with {len(pairs)} conversation pairs")
        return ConversationDataset(pairs, vocab, max_length)
