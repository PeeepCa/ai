"""
TinyStories dataset loader for pretraining
Loads roneneldan/TinyStories dataset - simple stories for learning basic language patterns
"""
import torch
from torch.utils.data import Dataset
from typing import List, Dict, Tuple
from datasets import load_dataset
from utils import encode_text, build_vocab


def load_tinystories_dataset(streaming: bool = False, split: str = "train"):
    """
    Load TinyStories dataset
    
    Args:
        streaming: Whether to use streaming mode
        split: Dataset split to load ("train" or "validation")
    
    Returns:
        Dataset or IterableDataset
    """
    try:
        dataset = load_dataset(
            "roneneldan/TinyStories",
            split=split,
            streaming=streaming
        )
        return dataset
    except Exception as e:
        print(f"Error loading TinyStories dataset: {e}")
        print("Make sure you have internet connection and the datasets library installed.")
        raise


def build_vocab_from_tinystories(
    max_size: int = 10000,
    sample_size: int = 10000
) -> Dict[str, int]:
    """
    Build vocabulary from TinyStories dataset
    
    Args:
        max_size: Maximum vocabulary size
        sample_size: Number of stories to use for vocab building
    
    Returns:
        Vocabulary dictionary mapping tokens to indices
    """
    print(f"Building vocabulary from {sample_size} TinyStories samples...")
    
    # Load dataset in streaming mode for efficient sampling
    dataset = load_tinystories_dataset(streaming=True, split="train")
    
    # Collect texts from sample
    texts = []
    for i, item in enumerate(dataset):
        if i >= sample_size:
            break
        
        # TinyStories has a 'text' field containing the story
        story = item.get('text', '')
        if story:
            texts.append(story)
        
        if (i + 1) % 1000 == 0:
            print(f"Processed {i + 1} stories for vocabulary...")
    
    print(f"Building vocabulary from {len(texts)} stories...")
    vocab = build_vocab(texts, max_size)
    print(f"Vocabulary built with {len(vocab)} tokens")
    
    return vocab


def get_tinystories_statistics(split: str = "train") -> Dict[str, any]:
    """
    Get statistics about the TinyStories dataset
    
    Args:
        split: Dataset split to analyze
    
    Returns:
        Dictionary with dataset statistics
    """
    # Load a small sample to get info
    dataset = load_tinystories_dataset(streaming=False, split=split)
    
    # Get basic info
    num_stories = len(dataset)
    
    # Sample some stories to get average length
    sample_size = min(1000, num_stories)
    story_lengths = []
    
    for i in range(sample_size):
        story = dataset[i].get('text', '')
        story_lengths.append(len(story.split()))
    
    avg_length = sum(story_lengths) / len(story_lengths) if story_lengths else 0
    max_length = max(story_lengths) if story_lengths else 0
    
    return {
        "split": split,
        "total_stories": num_stories,
        "avg_story_length_words": avg_length,
        "max_story_length_words": max_length,
        "sample_size": sample_size
    }


def create_tinystories_dataset(
    vocab: Dict[str, int],
    split: str = "train",
    max_length: int = 512,
    max_samples: int = None,
    streaming: bool = False
):
    """
    Create a dataset from TinyStories data
    
    Args:
        vocab: Vocabulary dictionary
        split: Dataset split to use
        max_length: Maximum sequence length
        max_samples: Maximum number of samples to use (None = all)
        streaming: Whether to use streaming mode
    
    Returns:
        ConversationDataset or IterableConversationDataset instance
    """
    from dataset import ConversationDataset, IterableConversationDataset
    
    dataset = load_tinystories_dataset(streaming=streaming, split=split)
    
    if streaming:
        # For streaming, we need to pass a callable that creates a fresh iterator for each epoch
        # This is critical because generators are exhausted after one pass
        def story_generator_factory():
            """Factory function that creates a fresh generator for each epoch"""
            count = 0
            for item in dataset:
                if max_samples and count >= max_samples:
                    break
                
                story = item.get('text', '')
                if not story:
                    continue
                
                # For language modeling, we use the story as both input and target
                # The model learns to predict the next token
                # We can split the story or use the whole story
                # For simplicity, we'll use the whole story as input and target
                # (shifted by one token during training)
                yield (story, story)
                count += 1
        
        # Create iterable dataset with the factory function (callable)
        return IterableConversationDataset(
            dataset=story_generator_factory,
            vocab=vocab,
            max_length=max_length
        )
    else:
        # For non-streaming, load all stories
        stories = []
        for i, item in enumerate(dataset):
            if max_samples and i >= max_samples:
                break
            
            story = item.get('text', '')
            if story:
                # Use story as both input and target for language modeling
                stories.append((story, story))
            
            if (i + 1) % 10000 == 0:
                print(f"Loaded {i + 1} stories...")
        
        print(f"Created dataset with {len(stories)} stories")
        return ConversationDataset(stories, vocab, max_length)
