"""
Hybrid neuro-symbolic model combining neural and symbolic reasoning
"""
from typing import Dict, List, Optional, Tuple, Any
import torch
from model import TransformerModel
from neural_engine import NeuralEngine
from symbolic_engine import SymbolicEngine
from knowledge_graph import KnowledgeGraph
from config import ModelConfig, GenerationConfig, SymbolicConfig, DEFAULT_RULES, DEFAULT_KNOWLEDGE


class HybridModel:
    """Neuro-symbolic hybrid model for chat"""
    
    def __init__(
        self,
        model: TransformerModel,
        vocab: Dict[str, int],
        model_config: ModelConfig,
        generation_config: Optional[GenerationConfig] = None,
        symbolic_config: Optional[SymbolicConfig] = None
    ):
        self.model_config = model_config
        self.generation_config = generation_config or GenerationConfig()
        self.symbolic_config = symbolic_config or SymbolicConfig()
        
        # Initialize neural engine
        self.neural_engine = NeuralEngine(
            model=model,
            vocab=vocab,
            config=model_config,
            generation_config=self.generation_config
        )
        
        # Initialize symbolic engine with knowledge graph
        self.knowledge_graph = KnowledgeGraph()
        self.symbolic_engine = SymbolicEngine(self.knowledge_graph)
        
        # Initialize with default knowledge and rules
        self._initialize_knowledge_base()
        self._initialize_rules()
        
        # Conversation history
        self.conversation_history: List[Dict[str, str]] = []
    
    def _initialize_knowledge_base(self) -> None:
        """Initialize knowledge base with default facts"""
        # Add entities
        for entity_name, entity_data in DEFAULT_KNOWLEDGE["entities"].items():
            entity_type = entity_data.get("type", "concept")
            description = entity_data.get("description", "")
            related = entity_data.get("related", [])
            
            self.knowledge_graph.add_entity(
                entity_name,
                entity_type,
                description=description,
                related=related
            )
        
        # Add facts
        for subject, predicate, obj in DEFAULT_KNOWLEDGE["facts"]:
            self.knowledge_graph.add_fact(subject, predicate, obj)
    
    def _initialize_rules(self) -> None:
        """Initialize reasoning rules"""
        for rule_data in DEFAULT_RULES:
            self.symbolic_engine.add_rule(
                name=rule_data["name"],
                rule_type=rule_data["type"],
                condition=rule_data["condition"],
                action=rule_data["action"],
                priority=rule_data.get("priority", 0),
                confidence=rule_data.get("confidence", 1.0)
            )
    
    def process_input(self, user_input: str) -> Dict[str, Any]:
        """
        Process user input through both neural and symbolic systems
        
        Returns:
            Dictionary containing analysis from both systems
        """
        # Neural processing
        neural_analysis = {
            "entities": self.neural_engine.extract_entities(user_input),
            "intents": self.neural_engine.classify_intent(user_input)
        }
        
        # Get primary intent
        primary_intent = max(neural_analysis["intents"].items(), key=lambda x: x[1])
        
        # Create context for symbolic reasoning
        context = {
            "text": user_input,
            "entities": neural_analysis["entities"],
            "intent": primary_intent[0],
            "intent_confidence": primary_intent[1],
            "has_entity": len(neural_analysis["entities"]) > 0
        }
        
        # Symbolic reasoning
        symbolic_analysis = self.symbolic_engine.infer(user_input, context)
        
        # Check neural confidence
        if primary_intent[1] < 0.5:
            context["neural_confidence"] = "low"
        else:
            context["neural_confidence"] = "high"
        
        return {
            "neural": neural_analysis,
            "symbolic": symbolic_analysis,
            "context": context
        }
    
    def generate_response(
        self,
        user_input: str,
        use_symbolic: bool = True
    ) -> Dict[str, Any]:
        """
        Generate response using hybrid approach
        
        Returns:
            Dictionary with response and metadata
        """
        # Process input
        analysis = self.process_input(user_input)
        
        # Generate neural response
        neural_response, neural_confidence = self.neural_engine.generate(
            user_input,
            max_length=self.generation_config.max_length,
            temperature=self.generation_config.temperature
        )
        
        # Determine response strategy based on symbolic rules
        response_strategy = "neural"  # default
        
        if use_symbolic and analysis["symbolic"]["applied_rules"]:
            # Get response type from symbolic reasoning
            for rule in analysis["symbolic"]["applied_rules"]:
                if "response_type" in rule:
                    response_strategy = rule["response_type"]
                    break
        
        # Generate final response based on strategy
        final_response = self._generate_hybrid_response(
            user_input=user_input,
            neural_response=neural_response,
            analysis=analysis,
            strategy=response_strategy
        )
        
        # Calculate combined confidence
        symbolic_confidence = analysis["symbolic"]["confidence"]
        combined_confidence = (
            self.generation_config.neural_weight * neural_confidence +
            self.generation_config.symbolic_weight * symbolic_confidence
        )
        
        # Build response object
        response_obj = {
            "response": final_response,
            "confidence": combined_confidence,
            "strategy": response_strategy,
            "neural_response": neural_response,
            "neural_confidence": neural_confidence,
            "symbolic_confidence": symbolic_confidence,
            "entities": analysis["neural"]["entities"],
            "intent": analysis["context"]["intent"],
            "facts_used": analysis["symbolic"]["facts"],
            "rules_applied": [r["_rule_name"] for r in analysis["symbolic"]["applied_rules"]]
        }
        
        # Update conversation history
        self.conversation_history.append({
            "user": user_input,
            "assistant": final_response,
            "metadata": response_obj
        })
        
        return response_obj
    
    def _generate_hybrid_response(
        self,
        user_input: str,
        neural_response: str,
        analysis: Dict[str, Any],
        strategy: str
    ) -> str:
        """Generate final response based on strategy"""
        
        if strategy == "greeting":
            greetings = [
                "Hello! How can I help you today?",
                "Hi there! What would you like to know?",
                "Greetings! I'm here to assist you."
            ]
            import random
            return random.choice(greetings)
        
        elif strategy == "factual":
            # Use knowledge graph for factual responses
            entities = analysis["neural"]["entities"]
            
            if entities:
                # Query knowledge about entities
                facts = []
                for entity in entities[:2]:  # Limit to first 2 entities
                    entity_facts = self.knowledge_graph.get_facts_about(entity)
                    facts.extend(entity_facts)
                
                if facts:
                    # Format facts into response
                    fact_strings = []
                    for subj, pred, obj in facts[:3]:  # Top 3 facts
                        fact_str = f"{subj} {pred.replace('_', ' ')} {obj}"
                        fact_strings.append(fact_str)
                    
                    return "Based on my knowledge: " + ". ".join(fact_strings) + "."
            
            # Fallback to neural if no facts found
            return neural_response
        
        elif strategy == "explanation":
            # Combine neural and symbolic for explanations
            entities = analysis["neural"]["entities"]
            
            if entities:
                # Get related information
                related_info = []
                for entity in entities[:1]:
                    info = self.symbolic_engine.query_knowledge(entity)
                    if info["metadata"]:
                        desc = info["metadata"].get("description", "")
                        if desc:
                            related_info.append(f"{entity}: {desc}")
                
                if related_info:
                    return related_info[0] + " " + neural_response
            
            return neural_response
        
        elif strategy == "uncertain":
            # Ask for clarification
            return "I'm not entirely sure I understand. Could you please rephrase or provide more details?"
        
        else:
            # Default: use neural response
            return neural_response
    
    def add_knowledge(self, subject: str, predicate: str, obj: str) -> bool:
        """Add new knowledge to the system"""
        return self.symbolic_engine.add_fact_to_kb(subject, predicate, obj)
    
    def query_knowledge(self, entity: str) -> Dict[str, Any]:
        """Query knowledge about an entity"""
        return self.symbolic_engine.query_knowledge(entity)
    
    def get_conversation_history(self) -> List[Dict[str, str]]:
        """Get conversation history"""
        return self.conversation_history
    
    def clear_conversation_history(self) -> None:
        """Clear conversation history"""
        self.conversation_history.clear()
    
    def explain_last_response(self) -> str:
        """Explain the reasoning behind the last response"""
        if not self.conversation_history:
            return "No previous responses to explain."
        
        last_turn = self.conversation_history[-1]
        metadata = last_turn.get("metadata", {})
        
        explanation_parts = [
            f"Strategy used: {metadata.get('strategy', 'unknown')}",
            f"Confidence: {metadata.get('confidence', 0):.2%}",
            f"Intent detected: {metadata.get('intent', 'unknown')}",
        ]
        
        if metadata.get("entities"):
            explanation_parts.append(f"Entities found: {', '.join(metadata['entities'])}")
        
        if metadata.get("rules_applied"):
            explanation_parts.append(f"Rules applied: {', '.join(metadata['rules_applied'])}")
        
        if metadata.get("facts_used"):
            explanation_parts.append(f"Facts used: {len(metadata['facts_used'])}")
        
        return "\n".join(explanation_parts)
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the hybrid model"""
        return {
            "conversation_turns": len(self.conversation_history),
            "neural_stats": {
                "vocab_size": len(self.neural_engine.vocab),
                "model_parameters": sum(p.numel() for p in self.neural_engine.model.parameters())
            },
            "symbolic_stats": self.symbolic_engine.get_statistics()
        }
