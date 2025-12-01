# Neuro-Symbolic Chat Model

A small-scale educational implementation of a **neuro-symbolic AI** system that combines neural networks with symbolic reasoning for intelligent chat conversations. Built in Python with PyTorch and MCP (Model Context Protocol) integration.

## 🧠 What is Neuro-Symbolic AI?

Neuro-symbolic AI combines two powerful approaches:

- **Neural Networks**: Excel at pattern recognition, learning from data, and handling ambiguity
- **Symbolic Reasoning**: Excel at logical inference, rule-based reasoning, and explainability

This hybrid approach provides:
- ✅ Better reasoning capabilities
- ✅ More explainable decisions
- ✅ Ability to incorporate domain knowledge
- ✅ Improved handling of edge cases

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    User Input                            │
└────────────────────┬────────────────────────────────────┘
                     │
        ┌────────────┴────────────┐
        │                         │
┌───────▼────────┐      ┌────────▼─────────┐
│ Neural Engine  │      │ Symbolic Engine  │
│                │      │                  │
│ • Transformer  │      │ • Knowledge Graph│
│ • Attention    │      │ • Rule Engine    │
│ • Embeddings   │      │ • Inference      │
└───────┬────────┘      └────────┬─────────┘
        │                        │
        └────────────┬───────────┘
                     │
            ┌────────▼─────────┐
            │  Hybrid Layer    │
            │                  │
            │ • Context Fusion │
            │ • Strategy Select│
            │ • Response Gen   │
            └────────┬─────────┘
                     │
            ┌────────▼─────────┐
            │    Response      │
            └──────────────────┘
```

## 📦 Components

### Neural Components
- **`model.py`**: Transformer architecture with multi-head attention
- **`neural_engine.py`**: Text generation, entity extraction, intent classification

### Symbolic Components
- **`knowledge_graph.py`**: Triple-based knowledge storage and querying
- **`symbolic_engine.py`**: Rule-based reasoning and inference

### Integration
- **`hybrid_model.py`**: Combines neural and symbolic systems
- **`config.py`**: Configuration for all components

### Training & Data
- **`dataset.py`**: Conversation dataset with sample data
- **`train.py`**: Training pipeline with checkpointing

### Interfaces
- **`chat_interface.py`**: Interactive command-line chat
- **`mcp_server.py`**: MCP protocol server
- **`examples.py`**: Usage examples and demonstrations

## 🚀 Quick Start

### 1. Install Dependencies

```bash
cd "c:/Users/pokorny/OneDrive - APAG Elektronik s.r.o/Documents/GitHub/ai/neurosymbolic_chat"
pip install -r requirements.txt
```

### 2. Train the Model

```bash
python train.py
```

This will:
- Build vocabulary from sample conversations
- Train a small transformer model (5-10 minutes on CPU)
- Save checkpoints to `checkpoints/`

### 3. Chat with the Model

```bash
python chat_interface.py
```

Available commands:
- `/help` - Show help
- `/stats` - Model statistics
- `/history` - Conversation history
- `/explain` - Explain last response
- `/query <entity>` - Query knowledge base
- `/add <subject> <predicate> <object>` - Add fact
- `/quit` - Exit

### 4. Run Examples

```bash
python examples.py
```

## 🔧 MCP Server Usage

Start the MCP server:

```bash
python mcp_server.py
```

The server provides:

**Resources:**
- `knowledge://base` - Knowledge base contents
- `model://info` - Model information
- `conversation://history` - Conversation history

**Tools:**
- `chat` - Chat with the model
- `query_knowledge` - Query knowledge base
- `add_fact` - Add new facts
- `explain` - Explain reasoning
- `get_statistics` - Get statistics

## 📚 Usage Examples

### Basic Chat

```python
from model import TransformerModel
from hybrid_model import HybridModel
from config import ModelConfig
from utils import load_vocab, load_checkpoint

# Load model
vocab = load_vocab("data/vocab.json")
model = TransformerModel(ModelConfig(vocab_size=len(vocab)))
load_checkpoint("checkpoints/best_model.pt", model)

# Create hybrid model
hybrid = HybridModel(model, vocab, ModelConfig(vocab_size=len(vocab)))

# Chat
response = hybrid.generate_response("What is AI?")
print(response['response'])
```

### Working with Knowledge Graph

```python
from knowledge_graph import KnowledgeGraph

kg = KnowledgeGraph()

# Add entities and facts
kg.add_entity("Python", "language", description="Programming language")
kg.add_fact("PyTorch", "written_in", "Python")

# Query
facts = kg.get_facts_about("Python")
related = kg.get_related_entities("Python")
```

### Symbolic Reasoning

```python
from symbolic_engine import SymbolicEngine
from knowledge_graph import KnowledgeGraph

kg = KnowledgeGraph()
engine = SymbolicEngine(kg)

# Add rule
engine.add_rule(
    name="greeting_rule",
    rule_type="implication",
    condition={"intent": "greeting"},
    action={"response_type": "greeting"}
)

# Infer
context = {"intent": "greeting", "entities": []}
result = engine.infer("Hello", context)
```

## 🎯 Model Details

### Neural Model
- **Architecture**: Transformer
- **Parameters**: ~100K (configurable)
- **Layers**: 3 transformer blocks
- **Attention Heads**: 4
- **Embedding Dimension**: 128
- **Vocabulary**: 5000 tokens

### Symbolic System
- **Knowledge Representation**: RDF-style triples (subject, predicate, object)
- **Reasoning**: Forward chaining inference
- **Rules**: Implication, equivalence, negation, conjunction, disjunction

### Hybrid Integration
- **Strategy Selection**: Rule-based response strategy
- **Confidence Fusion**: Weighted combination of neural and symbolic confidence
- **Context Management**: Maintains conversation history and context

## 🔬 Training Details

The model is trained on sample conversation pairs using:
- **Loss**: Cross-entropy
- **Optimizer**: Adam (lr=0.0001)
- **Batch Size**: 16
- **Epochs**: 10
- **Training Time**: ~5-10 minutes on CPU

To train with custom data:

```python
from dataset import create_dataset, build_vocab_from_conversations

# Your conversations
conversations = [
    ("Hello", "Hi there!"),
    ("How are you?", "I'm doing well, thanks!"),
    # ... more pairs
]

# Build vocab and create dataset
vocab = build_vocab_from_conversations(conversations)
dataset = create_dataset(vocab, custom_conversations=conversations)
```

## 📊 Configuration

Edit `config.py` to customize:

```python
@dataclass
class ModelConfig:
    vocab_size: int = 5000
    d_model: int = 128        # Model dimension
    n_heads: int = 4          # Attention heads
    n_layers: int = 3         # Transformer layers
    max_seq_length: int = 128

@dataclass
class GenerationConfig:
    temperature: float = 0.8
    top_k: int = 50
    top_p: float = 0.9
    neural_weight: float = 0.7    # Weight for neural
    symbolic_weight: float = 0.3  # Weight for symbolic
```

## 🧪 Testing

Test individual components:

```bash
# Test model initialization
python -c "from model import TransformerModel; from config import ModelConfig; print('Model OK')"

# Test knowledge graph
python -c "from knowledge_graph import KnowledgeGraph; kg = KnowledgeGraph(); print('KG OK')"

# Test MCP server
python mcp_server.py --test
```

## 📈 Extending the System

### Add Custom Knowledge

```python
hybrid.add_knowledge("subject", "predicate", "object")
```

### Add Custom Rules

```python
hybrid.symbolic_engine.add_rule(
    name="custom_rule",
    rule_type="implication",
    condition={"custom_field": "value"},
    action={"response_type": "custom"}
)
```

### Train on Larger Dataset

1. Prepare conversation pairs in `dataset.py`
2. Increase model size in `config.py`
3. Run `python train.py --epochs 20`

## 🎓 Educational Use

This implementation is designed for learning and experimentation:

- ✅ Clear, documented code
- ✅ Small enough to understand completely
- ✅ Demonstrates key concepts
- ✅ Easy to modify and extend

**Not suitable for production** - this is an educational demonstration.

## 🛠️ Troubleshooting

**Model not generating good responses?**
- Train for more epochs
- Increase model size
- Add more training data

**Out of memory?**
- Reduce batch size
- Reduce model dimension
- Reduce sequence length

**Slow training?**
- Use GPU if available (install `torch` with CUDA)
- Reduce model size
- Use fewer training examples

## 📝 File Structure

```
neurosymbolic_chat/
├── config.py              # Configuration
├── model.py               # Transformer model
├── neural_engine.py       # Neural inference
├── knowledge_graph.py     # Knowledge storage
├── symbolic_engine.py     # Symbolic reasoning
├── hybrid_model.py        # Integration layer
├── dataset.py             # Training data
├── train.py               # Training script
├── chat_interface.py      # CLI interface
├── mcp_server.py          # MCP server
├── examples.py            # Usage examples
├── utils.py               # Utilities
├── requirements.txt       # Dependencies
└── README.md              # This file

Generated during training:
├── checkpoints/           # Model checkpoints
├── data/                  # Vocabulary files
└── logs/                  # Training logs
```

## 🤝 Contributing

This is an educational project. Feel free to:
- Experiment with different architectures
- Add more sophisticated reasoning
- Improve the knowledge graph
- Extend the training data
- Add new features

## 📚 Further Reading

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Transformer paper
- [Neuro-Symbolic AI](https://arxiv.org/abs/2305.00813) - Survey paper
- [Knowledge Graphs](https://arxiv.org/abs/2003.02320) - Overview
- [MCP Protocol](https://modelcontextprotocol.io/) - Documentation

## 📄 License

This is an educational implementation. Use freely for learning and experimentation.

---

**Built with ❤️ for learning neuro-symbolic AI**
