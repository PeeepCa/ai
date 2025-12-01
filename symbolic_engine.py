"""
Symbolic reasoning engine with rule-based inference
"""
from typing import Dict, List, Set, Optional, Any, Callable, Tuple
from dataclasses import dataclass
from knowledge_graph import KnowledgeGraph


@dataclass
class Rule:
    """Represents a logical rule"""
    name: str
    rule_type: str  # implication, equivalence, negation, conjunction, disjunction
    condition: Dict[str, Any]
    action: Dict[str, Any]
    priority: int = 0
    confidence: float = 1.0


class SymbolicEngine:
    """Symbolic reasoning engine with rule-based inference"""
    
    def __init__(self, knowledge_graph: Optional[KnowledgeGraph] = None):
        self.knowledge_graph = knowledge_graph or KnowledgeGraph()
        self.rules: List[Rule] = []
        self.inference_cache: Dict[str, Any] = {}
    
    def add_rule(
        self,
        name: str,
        rule_type: str,
        condition: Dict[str, Any],
        action: Dict[str, Any],
        priority: int = 0,
        confidence: float = 1.0
    ) -> None:
        """Add a reasoning rule"""
        rule = Rule(
            name=name,
            rule_type=rule_type,
            condition=condition,
            action=action,
            priority=priority,
            confidence=confidence
        )
        self.rules.append(rule)
        
        # Sort rules by priority (higher priority first)
        self.rules.sort(key=lambda r: r.priority, reverse=True)
    
    def match_condition(self, condition: Dict[str, Any], context: Dict[str, Any]) -> bool:
        """Check if a condition matches the current context"""
        for key, value in condition.items():
            if key not in context:
                return False
            
            context_value = context[key]
            
            # Handle different value types
            if isinstance(value, str):
                if context_value != value:
                    return False
            elif isinstance(value, (list, set)):
                if context_value not in value:
                    return False
            elif isinstance(value, dict):
                # Nested condition
                if not self.match_condition(value, context_value):
                    return False
            elif callable(value):
                # Custom predicate function
                if not value(context_value):
                    return False
        
        return True
    
    def apply_rules(self, context: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Apply all matching rules to the context"""
        actions = []
        
        for rule in self.rules:
            if self.match_condition(rule.condition, context):
                action_with_metadata = {
                    **rule.action,
                    "_rule_name": rule.name,
                    "_rule_type": rule.rule_type,
                    "_confidence": rule.confidence
                }
                actions.append(action_with_metadata)
        
        return actions
    
    def infer(
        self,
        query: str,
        context: Dict[str, Any],
        max_depth: int = 5
    ) -> Dict[str, Any]:
        """
        Perform inference based on query and context
        
        Args:
            query: The query to answer
            context: Current context including entities, intents, etc.
            max_depth: Maximum inference depth
        
        Returns:
            Inference results with confidence scores
        """
        # Check cache
        cache_key = f"{query}:{str(context)}"
        if cache_key in self.inference_cache:
            return self.inference_cache[cache_key]
        
        results = {
            "query": query,
            "facts": [],
            "inferred_facts": [],
            "applied_rules": [],
            "confidence": 0.0
        }
        
        # Extract entities from context
        entities = context.get("entities", [])
        
        # Query knowledge graph for relevant facts
        for entity in entities:
            facts = self.knowledge_graph.get_facts_about(entity)
            results["facts"].extend(facts)
        
        # Apply rules
        applied_actions = self.apply_rules(context)
        results["applied_rules"] = applied_actions
        
        # Perform forward chaining inference
        inferred = self._forward_chaining(context, max_depth)
        results["inferred_facts"] = inferred
        
        # Calculate overall confidence
        if applied_actions:
            avg_confidence = sum(a.get("_confidence", 0.5) for a in applied_actions) / len(applied_actions)
            results["confidence"] = avg_confidence
        else:
            results["confidence"] = 0.3  # Low confidence if no rules matched
        
        # Cache results
        self.inference_cache[cache_key] = results
        
        return results
    
    def _forward_chaining(
        self,
        context: Dict[str, Any],
        max_depth: int
    ) -> List[Tuple[str, str, str]]:
        """Perform forward chaining inference"""
        inferred_facts = []
        current_context = context.copy()
        
        for depth in range(max_depth):
            new_facts = []
            
            # Apply implication rules
            for rule in self.rules:
                if rule.rule_type == "implication":
                    if self.match_condition(rule.condition, current_context):
                        # Extract new facts from action
                        if "infer_fact" in rule.action:
                            fact = rule.action["infer_fact"]
                            if isinstance(fact, tuple) and len(fact) == 3:
                                new_facts.append(fact)
            
            if not new_facts:
                break
            
            # Add new facts to knowledge graph and context
            for fact in new_facts:
                if fact not in inferred_facts:
                    inferred_facts.append(fact)
                    self.knowledge_graph.add_fact(*fact)
            
            # Update context with new facts
            current_context["inferred_facts"] = inferred_facts
        
        return inferred_facts
    
    def explain_reasoning(self, query: str, context: Dict[str, Any]) -> str:
        """Generate natural language explanation of reasoning"""
        results = self.infer(query, context)
        
        explanation_parts = []
        
        # Explain facts found
        if results["facts"]:
            explanation_parts.append(f"I found {len(results['facts'])} relevant facts in my knowledge base.")
        
        # Explain rules applied
        if results["applied_rules"]:
            rule_names = [r["_rule_name"] for r in results["applied_rules"]]
            explanation_parts.append(f"I applied the following rules: {', '.join(rule_names)}.")
        
        # Explain inferred facts
        if results["inferred_facts"]:
            explanation_parts.append(f"I inferred {len(results['inferred_facts'])} new facts through logical reasoning.")
        
        # Confidence
        confidence_pct = int(results["confidence"] * 100)
        explanation_parts.append(f"My confidence in this reasoning is {confidence_pct}%.")
        
        return " ".join(explanation_parts)
    
    def query_knowledge(self, entity: str) -> Dict[str, Any]:
        """Query knowledge graph about an entity"""
        facts = self.knowledge_graph.get_facts_about(entity)
        entity_info = self.knowledge_graph.get_entity_info(entity)
        related = self.knowledge_graph.get_related_entities(entity, max_depth=2)
        
        return {
            "entity": entity,
            "facts": facts,
            "metadata": entity_info,
            "related_entities": list(related)
        }
    
    def add_fact_to_kb(self, subject: str, predicate: str, obj: str) -> bool:
        """Add a fact to the knowledge base"""
        try:
            self.knowledge_graph.add_fact(subject, predicate, obj)
            # Clear cache as knowledge base changed
            self.inference_cache.clear()
            return True
        except Exception as e:
            print(f"Error adding fact: {e}")
            return False
    
    def check_consistency(self) -> List[str]:
        """Check for logical inconsistencies in the knowledge base"""
        inconsistencies = []
        
        # Check for contradictions (simplified)
        # In a full implementation, use a proper logic solver
        
        # Example: Check for X is_a Y and X is_not Y
        is_a_facts = self.knowledge_graph.get_facts_with_predicate("is_a")
        is_not_facts = self.knowledge_graph.get_facts_with_predicate("is_not")
        
        is_a_set = {(s, o) for s, _, o in is_a_facts}
        is_not_set = {(s, o) for s, _, o in is_not_facts}
        
        contradictions = is_a_set.intersection(is_not_set)
        
        for subject, obj in contradictions:
            inconsistencies.append(f"Contradiction: {subject} is both '{obj}' and not '{obj}'")
        
        return inconsistencies
    
    def clear_cache(self) -> None:
        """Clear the inference cache"""
        self.inference_cache.clear()
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the symbolic engine"""
        return {
            "num_rules": len(self.rules),
            "knowledge_graph_stats": self.knowledge_graph.get_statistics(),
            "cache_size": len(self.inference_cache)
        }
