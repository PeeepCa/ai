"""
Dataset for training the neural model
"""
import torch
from torch.utils.data import Dataset
from typing import List, Dict, Tuple
from utils import encode_text, build_vocab


# Sample conversation data for training
SAMPLE_CONVERSATIONS = [
    ("Hello", "Hello! How can I help you today?"),
    ("Hi there", "Hi! What would you like to know?"),
    ("What is AI?", "AI stands for Artificial Intelligence, which is the simulation of human intelligence by machines."),
    ("Tell me about neural networks", "Neural networks are computing systems inspired by biological neural networks that learn from data."),
    ("What is machine learning?", "Machine learning is a subset of AI that enables systems to learn and improve from experience."),
    ("How does deep learning work?", "Deep learning uses neural networks with multiple layers to learn hierarchical representations of data."),
    ("What is symbolic AI?", "Symbolic AI uses high-level symbolic representations and logic-based reasoning."),
    ("Explain neuro-symbolic AI", "Neuro-symbolic AI combines neural networks with symbolic reasoning for more robust intelligence."),
    ("What can you do?", "I can answer questions, explain concepts, and have conversations using both neural and symbolic reasoning."),
    ("Thank you", "You're welcome! Feel free to ask if you have more questions."),
    ("Goodbye", "Goodbye! Have a great day!"),
    ("What is the difference between AI and ML?", "AI is the broader concept of machines being able to carry out tasks intelligently, while ML is a specific approach to achieve AI through learning from data."),
    ("Can you explain transformers?", "Transformers are neural network architectures that use attention mechanisms to process sequential data efficiently."),
    ("What is attention mechanism?", "Attention mechanisms allow models to focus on relevant parts of the input when making predictions."),
    ("How do knowledge graphs work?", "Knowledge graphs store information as entities and relationships, enabling structured reasoning and inference."),
    ("What is inference?", "Inference is the process of deriving logical conclusions from premises or evidence."),
    ("Tell me about logic", "Logic is the systematic study of valid reasoning and inference."),
    ("What are facts?", "Facts are statements that can be proven to be true or false."),
    ("How do rules work?", "Rules define logical relationships between conditions and conclusions."),
    ("What is reasoning?", "Reasoning is the process of thinking about something in a logical way to form conclusions."),
]


class ConversationDataset(Dataset):
    """Dataset for conversation pairs"""
    
    def __init__(
        self,
        conversations: List[Tuple[str, str]],
        vocab: Dict[str, int],
        max_length: int = 128
    ):
        self.conversations = conversations
        self.vocab = vocab
        self.max_length = max_length
    
    def __len__(self) -> int:
        return len(self.conversations)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        user_input, response = self.conversations[idx]
        
        # Encode input and response
        input_ids = encode_text(user_input, self.vocab, self.max_length, add_special_tokens=True)
        target_ids = encode_text(response, self.vocab, self.max_length, add_special_tokens=True)
        
        # Convert to tensors
        input_tensor = torch.tensor(input_ids, dtype=torch.long)
        target_tensor = torch.tensor(target_ids, dtype=torch.long)
        
        return {
            "input_ids": input_tensor,
            "target_ids": target_tensor,
            "input_text": user_input,
            "target_text": response
        }


class IterableConversationDataset(torch.utils.data.IterableDataset):
    """Iterable Dataset for large conversation datasets (streaming)"""
    
    def __init__(
        self,
        dataset,
        vocab: Dict[str, int],
        max_length: int = 128
    ):
        # Store the dataset - it should be either:
        # 1. A HuggingFace IterableDataset (which creates new iterator on each iter())
        # 2. A callable that returns an iterator
        self.dataset = dataset
        self.vocab = vocab
        self.max_length = max_length
    
    def __iter__(self):
        # Get a fresh iterator for this epoch
        # If dataset is callable, call it to get a new iterator
        # Otherwise, iterate over it directly (HF datasets handle this correctly)
        dataset_iter = self.dataset() if callable(self.dataset) else iter(self.dataset)
        
        for item in dataset_iter:
            # Extract user-assistant pairs (simplified logic matching nemotron_dataset)
            # Note: This assumes the underlying dataset yields items compatible with our processing logic
            # For Nemotron, we might need to process the raw item here or ensure the passed dataset
            # is already yielding (user, response) tuples.
            # To keep it generic, let's assume the passed dataset yields (user, response) tuples
            # or we handle the raw item if it's a dict.
            
            user_input, response = None, None
            
            if isinstance(item, tuple) and len(item) == 2:
                user_input, response = item
            elif isinstance(item, dict):
                # Try to extract from dict if it's a raw sample
                # This logic duplicates some of nemotron_dataset.py but is needed if we stream raw data
                # For now, let's assume the caller (nemotron_dataset) handles the extraction and yields pairs
                pass
            
            if user_input and response:
                # Encode
                input_ids = encode_text(user_input, self.vocab, self.max_length, add_special_tokens=True)
                target_ids = encode_text(response, self.vocab, self.max_length, add_special_tokens=True)
                
                yield {
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "target_ids": torch.tensor(target_ids, dtype=torch.long),
                    "input_text": user_input,
                    "target_text": response
                }


def create_dataset(
    vocab: Dict[str, int],
    max_length: int = 128,
    custom_conversations: List[Tuple[str, str]] = None
) -> ConversationDataset:
    """Create a conversation dataset"""
    conversations = custom_conversations or SAMPLE_CONVERSATIONS
    return ConversationDataset(conversations, vocab, max_length)


def build_vocab_from_conversations(
    conversations: List[Tuple[str, str]] = None,
    max_size: int = 5000
) -> Dict[str, int]:
    """Build vocabulary from conversation data"""
    conversations = conversations or SAMPLE_CONVERSATIONS
    
    # Extract all texts
    texts = []
    for user_input, response in conversations:
        texts.append(user_input)
        texts.append(response)
    
    # Build vocabulary
    vocab = build_vocab(texts, max_size)
    return vocab


def get_data_statistics(dataset: ConversationDataset) -> Dict[str, any]:
    """Get statistics about the dataset"""
    total_samples = len(dataset)
    
    input_lengths = []
    target_lengths = []
    
    for i in range(total_samples):
        sample = dataset[i]
        input_ids = sample["input_ids"]
        target_ids = sample["target_ids"]
        
        # Count non-padding tokens
        input_len = (input_ids != dataset.vocab["<PAD>"]).sum().item()
        target_len = (target_ids != dataset.vocab["<PAD>"]).sum().item()
        
        input_lengths.append(input_len)
        target_lengths.append(target_len)
    
    return {
        "total_samples": total_samples,
        "avg_input_length": sum(input_lengths) / len(input_lengths),
        "avg_target_length": sum(target_lengths) / len(target_lengths),
        "max_input_length": max(input_lengths),
        "max_target_length": max(target_lengths),
        "vocab_size": len(dataset.vocab)
    }
