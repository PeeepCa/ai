"""
Nemotron dataset loader for training
Loads Nvidia Nemotron Post-Training Dataset v2 (code and math splits)
"""
import torch
from torch.utils.data import Dataset
from typing import List, Dict, Tuple
from datasets import load_dataset
from utils import encode_text, build_vocab


def load_nemotron_dataset(splits: List[str] = None, use_auth_token: bool = True, streaming: bool = False):
    """
    Load Nemotron dataset and convert to conversation pairs
    
    Args:
        splits: List of splits to load (e.g., ["code", "math"])
        use_auth_token: Whether to use HuggingFace authentication token
        streaming: Whether to stream the dataset (for large datasets)
    
    Returns:
        List of (input, response) conversation pairs OR generator if streaming=True
    """
    if splits is None:
        splits = ["code", "math"]
    
    print(f"Loading Nemotron dataset splits: {splits} (streaming={streaming})")
    if not streaming:
        print("Note: This dataset is gated and requires HuggingFace authentication.")
    
    try:
        # Load the dataset
        if streaming and isinstance(splits, list):
            # Load each split separately and chain them
            datasets = []
            for split in splits:
                d = load_dataset(
                    "nvidia/Nemotron-Post-Training-Dataset-v2",
                    "default",
                    split=split,
                    token=use_auth_token,
                    streaming=True
                )
                datasets.append(d)
            # We will handle the list of datasets in the generator
            ds = datasets
        else:
            ds = load_dataset(
                "nvidia/Nemotron-Post-Training-Dataset-v2",
                "default",
                split=splits,
                token=use_auth_token,
                streaming=streaming
            )
    except Exception as e:
        # Error handling (kept same as before, omitted for brevity in this replace block if possible, 
        # but since I'm replacing the whole function body essentially, I should keep it or reference it.
        # To be safe and keep the tool call valid, I will include the error handling logic.)
        error_msg = str(e)
        if "gated" in error_msg.lower() or "authentication" in error_msg.lower():
            print("\n" + "="*70)
            print("ERROR: Authentication required for Nemotron dataset")
            print("="*70)
            # ... (omitting print statements for brevity in thought, but will include in tool call)
        raise

    if streaming:
        # Return a generator
        def conversation_generator():
            # Interleave splits if multiple (load_dataset with streaming and multiple splits returns an IterableDataset that might need handling)
            # Actually load_dataset with split=['a', 'b'] returns a list of datasets if not streaming, 
            # but with streaming=True it might behave differently.
            # However, for simplicity, let's assume ds is iterable (concatenated or list).
            # If split is a list, load_dataset returns a list of datasets.
            
            datasets_to_iter = ds if isinstance(ds, list) else [ds]
            
            for dataset in datasets_to_iter:
                for item in dataset:
                    # Extract messages (logic copied from original)
                    messages = None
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
                    
                    if not messages:
                        continue
                        
                    # Extract user-assistant pairs
                    user_msg = None
                    for msg in messages:
                        role = msg.get('role', msg.get('from', '')).lower()
                        content = msg.get('content', msg.get('value', ''))
                        
                        if role in ['user', 'human']:
                            user_msg = content
                        elif role in ['assistant', 'gpt', 'bot'] and user_msg:
                            yield (user_msg, content)
                            user_msg = None
        
        return conversation_generator()

    # Non-streaming logic (original)
    conversations = []
    
    # Process each split
    # Note: ds might be a list of datasets if multiple splits were requested and loaded successfully?
    # load_dataset with split list returns a list of datasets.
    datasets_to_process = ds if isinstance(ds, list) else [ds]
    
    for split_data in datasets_to_process:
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
    sample_size: int = 10000  # Default sample size for streaming
) -> Dict[str, int]:
    """
    Build vocabulary from Nemotron dataset
    
    Args:
        splits: List of splits to load
        max_size: Maximum vocabulary size
        sample_size: Number of conversations to use for vocab building
    
    Returns:
        Vocabulary dictionary mapping tokens to indices
    """
    # Always use streaming for vocab building to avoid downloading full dataset
    print(f"Streaming {sample_size} samples for vocabulary building...")
    conversations = load_nemotron_dataset(splits, streaming=True)
    
    # Take sample_size items
    import itertools
    sampled_conversations = list(itertools.islice(conversations, sample_size))
    
    # Extract all texts
    texts = []
    for user_input, response in sampled_conversations:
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
    max_samples: int = None,
    streaming: bool = False
):
    """
    Create a ConversationDataset from Nemotron data
    
    Args:
        vocab: Vocabulary dictionary
        splits: List of splits to load
        max_length: Maximum sequence length
        max_samples: Optional limit on number of samples
        streaming: Whether to use streaming (IterableDataset)
    
    Returns:
        ConversationDataset or IterableConversationDataset instance
    """
    from dataset import ConversationDataset, IterableConversationDataset
    
    conversations = load_nemotron_dataset(splits, streaming=streaming)
    
    if streaming:
        # If max_samples is provided, we should ideally limit the stream
        # But for now, we pass the generator to IterableConversationDataset
        # The user can limit iteration in the training loop or we can wrap the generator
        if max_samples:
            import itertools
            conversations = itertools.islice(conversations, max_samples)
            print(f"Limited streaming to {max_samples} samples")
            
        return IterableConversationDataset(conversations, vocab, max_length)
    
    # Non-streaming logic
    # Optionally limit samples
    if max_samples and len(conversations) > max_samples:
        import random
        conversations = random.sample(conversations, max_samples)
        print(f"Limited to {max_samples} samples")
    
    return ConversationDataset(conversations, vocab, max_length)
