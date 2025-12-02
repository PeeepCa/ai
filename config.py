"""
Configuration for the Neuro-Symbolic Chat Model
"""
from dataclasses import dataclass
from typing import List, Dict, Any


@dataclass
class ModelConfig:
    """Configuration for the neural transformer model
    
    Optimized for large datasets like nvidia/Nemotron-CC-v2.
    For even larger models, consider scaling d_model to 256-512,
    n_layers to 6-12, but ensure sufficient GPU/MPS memory.
    """
    # Model architecture
    vocab_size: int = 30000  # Increased for better coverage of large, diverse datasets
    d_model: int = 128  # Moderate size for M-series chip compatibility
    n_heads: int = 4
    n_layers: int = 3
    d_ff: int = 512
    max_seq_length: int = 512  # Increased to handle longer sequences
    dropout: float = 0.1
    
    # Special tokens
    pad_token: str = "<PAD>"
    sos_token: str = "<SOS>"
    eos_token: str = "<EOS>"
    unk_token: str = "<UNK>"
    
    def __post_init__(self):
        """Validate configuration"""
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"


@dataclass
class TrainingConfig:
    """Configuration for model training
    
    Optimized for large datasets with gradient accumulation and streaming support.
    """
    # Training hyperparameters
    batch_size: int = 8  # Reduced for better memory management with large datasets
    learning_rate: float = 0.0001
    num_epochs: int = 10
    warmup_steps: int = 100
    gradient_clip: float = 1.0
    gradient_accumulation_steps: int = 4  # Simulate batch_size of 32 (8 * 4)
    
    # Paths
    checkpoint_dir: str = "checkpoints"
    data_dir: str = "data"
    log_dir: str = "logs"
    
    # Logging and checkpointing
    log_interval: int = 10
    save_interval: int = 500  # Save less frequently for long training runs
    eval_interval: int = 100  # Evaluate less frequently
    checkpoint_every_n_steps: int = 1000  # Additional step-based checkpointing
    
    # Device
    device: str = "cpu"  # Will auto-detect CUDA/MPS if available


@dataclass
class DataConfig:
    """Configuration for data loading and preprocessing
    
    Optimized for various datasets:
    - TinyStories: Pretraining with simple stories
    - OpenHermes-2.5: Instruction tuning with conversations
    - Nemotron: Large-scale training (requires authentication)
    """
    # Dataset selection
    dataset_name: str = "tinystories"  # Options: sample, tinystories, openhermes, nemotron
    
    # Dataset settings
    use_streaming: bool = True  # Enable streaming for large datasets
    max_samples: int = None  # None = use all samples, set to limit for testing
    max_samples_vocab: int = 10000  # Samples to use for vocabulary building
    
    # Streaming settings
    streaming_buffer_size: int = 10000  # Buffer size for streaming datasets
    num_workers: int = 0  # 0 for Windows, 4+ for Linux/Mac
    
    # Preprocessing
    max_length: int = 512  # Maximum sequence length (should match ModelConfig)
    truncation: bool = True
    padding: str = "max_length"  # or "longest" for dynamic padding
    
    # Vocabulary settings
    vocab_max_size: int = 30000  # Maximum vocabulary size
    vocab_min_frequency: int = 2  # Minimum token frequency to include in vocab
    
    # Dataset-specific settings
    nemotron_splits: list = None  # For Nemotron: ["code", "math"]
    tinystories_split: str = "train"  # For TinyStories: "train" or "validation"
    openhermes_split: str = "train"  # For OpenHermes: "train"
    
    def __post_init__(self):
        if self.nemotron_splits is None:
            self.nemotron_splits = ["code", "math"]


@dataclass
class SymbolicConfig:
    """Configuration for symbolic reasoning engine"""
    # Knowledge graph settings
    max_facts: int = 10000
    max_rules: int = 1000
    
    # Inference settings
    max_inference_depth: int = 5
    confidence_threshold: float = 0.7
    
    # Rule types
    rule_types: List[str] = None
    
    def __post_init__(self):
        if self.rule_types is None:
            self.rule_types = [
                "implication",  # if X then Y
                "equivalence",  # X if and only if Y
                "negation",     # not X
                "conjunction",  # X and Y
                "disjunction"   # X or Y
            ]


@dataclass
class MCPConfig:
    """Configuration for MCP server"""
    server_name: str = "neurosymbolic-chat"
    server_version: str = "0.1.0"
    
    # Server settings
    max_context_length: int = 2048
    response_timeout: int = 30
    
    # Available tools
    tools: List[str] = None
    
    # Available resources
    resources: List[str] = None
    
    def __post_init__(self):
        if self.tools is None:
            self.tools = [
                "chat",
                "query_knowledge",
                "add_fact",
                "add_rule",
                "infer"
            ]
        
        if self.resources is None:
            self.resources = [
                "knowledge_base",
                "model_info",
                "conversation_history"
            ]


# Predefined symbolic rules for demonstration
DEFAULT_RULES = [
    {
        "name": "greeting_response",
        "type": "implication",
        "condition": {"intent": "greeting"},
        "action": {"response_type": "greeting", "tone": "friendly"}
    },
    {
        "name": "question_about_ai",
        "type": "implication",
        "condition": {"topic": "artificial_intelligence", "intent": "question"},
        "action": {"response_type": "explanation", "use_knowledge_graph": True}
    },
    {
        "name": "factual_query",
        "type": "implication",
        "condition": {"intent": "query", "has_entity": True},
        "action": {"response_type": "factual", "search_knowledge_graph": True}
    },
    {
        "name": "uncertain_response",
        "type": "implication",
        "condition": {"neural_confidence": "low"},
        "action": {"response_type": "uncertain", "ask_clarification": True}
    }
]

# Sample knowledge base for demonstration
DEFAULT_KNOWLEDGE = {
    "entities": {
        "AI": {
            "type": "concept",
            "description": "Artificial Intelligence",
            "related": ["machine_learning", "neural_networks", "symbolic_ai"]
        },
        "neural_networks": {
            "type": "concept",
            "description": "Computing systems inspired by biological neural networks",
            "related": ["deep_learning", "AI", "backpropagation"]
        },
        "symbolic_ai": {
            "type": "concept",
            "description": "AI based on high-level symbolic representations",
            "related": ["AI", "logic", "knowledge_graphs"]
        },
        "neuro_symbolic": {
            "type": "concept",
            "description": "Hybrid approach combining neural and symbolic AI",
            "related": ["AI", "neural_networks", "symbolic_ai"]
        }
    },
    "facts": [
        ("AI", "is_a", "field_of_study"),
        ("neural_networks", "part_of", "AI"),
        ("symbolic_ai", "part_of", "AI"),
        ("neuro_symbolic", "combines", "neural_networks"),
        ("neuro_symbolic", "combines", "symbolic_ai"),
        ("neural_networks", "good_at", "pattern_recognition"),
        ("symbolic_ai", "good_at", "logical_reasoning"),
    ]
}


# Generation settings
@dataclass
class GenerationConfig:
    """Configuration for text generation"""
    max_length: int = 100
    temperature: float = 0.8
    top_k: int = 50
    top_p: float = 0.9
    repetition_penalty: float = 1.2
    num_beams: int = 1  # 1 = greedy/sampling, >1 = beam search
    
    # Hybrid settings
    use_symbolic_constraints: bool = True
    symbolic_weight: float = 0.3  # Weight for symbolic reasoning in final response
    neural_weight: float = 0.7    # Weight for neural generation
