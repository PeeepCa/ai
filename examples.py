"""
Example usage scripts for the neuro-symbolic chat model
"""
from model import TransformerModel
from hybrid_model import HybridModel
from knowledge_graph import KnowledgeGraph
from symbolic_engine import SymbolicEngine
from config import ModelConfig, GenerationConfig
from utils import load_vocab, load_checkpoint


def example_basic_chat():
    """Example: Basic chat interaction"""
    print("=" * 60)
    print("Example 1: Basic Chat Interaction")
    print("=" * 60)
    
    # Load model
    vocab = load_vocab("data/vocab.json")
    model_config = ModelConfig(vocab_size=len(vocab))
    model = TransformerModel(model_config)
    
    try:
        load_checkpoint("checkpoints/best_model.pt", model)
    except FileNotFoundError:
        print("Warning: Using untrained model")
    
    # Create hybrid model
    hybrid = HybridModel(model, vocab, model_config)
    
    # Chat examples
    questions = [
        "Hello!",
        "What is AI?",
        "Tell me about neural networks",
        "What is symbolic AI?",
    ]
    
    for question in questions:
        print(f"\nUser: {question}")
        response = hybrid.generate_response(question)
        print(f"Assistant: {response['response']}")
        print(f"  (Confidence: {response['confidence']:.2%}, Strategy: {response['strategy']})")


def example_knowledge_graph():
    """Example: Working with knowledge graph"""
    print("\n" + "=" * 60)
    print("Example 2: Knowledge Graph Operations")
    print("=" * 60)
    
    kg = KnowledgeGraph()
    
    # Add entities
    kg.add_entity("Python", "programming_language", description="A high-level programming language")
    kg.add_entity("PyTorch", "library", description="Deep learning framework")
    kg.add_entity("TensorFlow", "library", description="Machine learning framework")
    
    # Add facts
    kg.add_fact("PyTorch", "written_in", "Python")
    kg.add_fact("TensorFlow", "written_in", "Python")
    kg.add_fact("PyTorch", "used_for", "deep_learning")
    kg.add_fact("TensorFlow", "used_for", "machine_learning")
    
    print(f"\nKnowledge Graph Statistics: {kg.get_statistics()}")
    
    # Query facts
    print("\nFacts about Python:")
    python_facts = kg.get_facts_with_object("Python")
    for subj, pred, obj in python_facts:
        print(f"  - {subj} {pred} {obj}")
    
    # Find related entities
    print("\nEntities related to Python:")
    related = kg.get_related_entities("Python", max_depth=1)
    print(f"  {related}")
    
    # Find path
    print("\nPath from PyTorch to machine_learning:")
    path = kg.find_path("PyTorch", "machine_learning")
    if path:
        for subj, pred, obj in path:
            print(f"  {subj} --[{pred}]--> {obj}")


def example_symbolic_reasoning():
    """Example: Symbolic reasoning with rules"""
    print("\n" + "=" * 60)
    print("Example 3: Symbolic Reasoning")
    print("=" * 60)
    
    kg = KnowledgeGraph()
    engine = SymbolicEngine(kg)
    
    # Add knowledge
    kg.add_fact("dog", "is_a", "animal")
    kg.add_fact("cat", "is_a", "animal")
    kg.add_fact("animal", "has", "life")
    
    # Add rules
    engine.add_rule(
        name="animal_classification",
        rule_type="implication",
        condition={"entities": lambda e: "dog" in e or "cat" in e},
        action={"response_type": "classification", "category": "animal"}
    )
    
    # Test inference
    context = {
        "entities": ["dog"],
        "intent": "question"
    }
    
    print("\nContext:", context)
    result = engine.infer("What is a dog?", context)
    print(f"\nInference Results:")
    print(f"  Facts found: {len(result['facts'])}")
    print(f"  Rules applied: {[r['_rule_name'] for r in result['applied_rules']]}")
    print(f"  Confidence: {result['confidence']:.2%}")
    
    # Explanation
    explanation = engine.explain_reasoning("What is a dog?", context)
    print(f"\nExplanation: {explanation}")


def example_hybrid_reasoning():
    """Example: Hybrid neuro-symbolic reasoning"""
    print("\n" + "=" * 60)
    print("Example 4: Hybrid Neuro-Symbolic Reasoning")
    print("=" * 60)
    
    # Load model
    vocab = load_vocab("data/vocab.json")
    model_config = ModelConfig(vocab_size=len(vocab))
    model = TransformerModel(model_config)
    
    try:
        load_checkpoint("checkpoints/best_model.pt", model)
    except FileNotFoundError:
        print("Warning: Using untrained model")
    
    # Create hybrid model
    hybrid = HybridModel(model, vocab, model_config)
    
    # Add custom knowledge
    hybrid.add_knowledge("neuro_symbolic", "is_a", "AI_approach")
    hybrid.add_knowledge("neuro_symbolic", "combines", "neural_networks")
    hybrid.add_knowledge("neuro_symbolic", "combines", "symbolic_reasoning")
    
    # Query with hybrid reasoning
    question = "What is neuro-symbolic AI?"
    print(f"\nQuestion: {question}")
    
    response = hybrid.generate_response(question)
    
    print(f"\nResponse: {response['response']}")
    print(f"\nMetadata:")
    print(f"  Strategy: {response['strategy']}")
    print(f"  Neural confidence: {response['neural_confidence']:.2%}")
    print(f"  Symbolic confidence: {response['symbolic_confidence']:.2%}")
    print(f"  Combined confidence: {response['confidence']:.2%}")
    print(f"  Entities detected: {response['entities']}")
    print(f"  Intent: {response['intent']}")
    print(f"  Facts used: {len(response['facts_used'])}")
    print(f"  Rules applied: {response['rules_applied']}")
    
    # Explain reasoning
    print(f"\nExplanation:")
    print(hybrid.explain_last_response())


def example_conversation_flow():
    """Example: Multi-turn conversation"""
    print("\n" + "=" * 60)
    print("Example 5: Multi-turn Conversation")
    print("=" * 60)
    
    # Load model
    vocab = load_vocab("data/vocab.json")
    model_config = ModelConfig(vocab_size=len(vocab))
    model = TransformerModel(model_config)
    
    try:
        load_checkpoint("checkpoints/best_model.pt", model)
    except FileNotFoundError:
        print("Warning: Using untrained model")
    
    # Create hybrid model
    hybrid = HybridModel(model, vocab, model_config)
    
    # Conversation
    conversation = [
        "Hello!",
        "What is AI?",
        "Can you explain neural networks?",
        "How is that different from symbolic AI?",
        "Thank you!"
    ]
    
    for user_input in conversation:
        print(f"\nUser: {user_input}")
        response = hybrid.generate_response(user_input)
        print(f"Assistant: {response['response']}")
    
    # Show statistics
    print(f"\n\nConversation Statistics:")
    stats = hybrid.get_statistics()
    print(f"  Total turns: {stats['conversation_turns']}")
    print(f"  Knowledge base facts: {stats['symbolic_stats']['knowledge_graph_stats']['num_facts']}")


def main():
    """Run all examples"""
    print("\n" + "=" * 60)
    print("Neuro-Symbolic Chat Model - Examples")
    print("=" * 60)
    
    try:
        example_basic_chat()
        example_knowledge_graph()
        example_symbolic_reasoning()
        example_hybrid_reasoning()
        example_conversation_flow()
        
        print("\n" + "=" * 60)
        print("All examples completed!")
        print("=" * 60)
    
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("\nPlease train the model first by running:")
        print("  python train.py")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
