"""
Knowledge graph for symbolic reasoning
"""
from typing import Dict, List, Set, Tuple, Optional, Any
from collections import defaultdict
import json


class KnowledgeGraph:
    """Knowledge graph for storing and querying facts"""
    
    def __init__(self):
        # Store facts as (subject, predicate, object) triples
        self.facts: Set[Tuple[str, str, str]] = set()
        
        # Index for efficient querying
        self.subject_index: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
        self.object_index: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
        self.predicate_index: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)
        
        # Entity metadata
        self.entities: Dict[str, Dict[str, Any]] = {}
    
    def add_fact(self, subject: str, predicate: str, obj: str) -> None:
        """Add a fact to the knowledge graph"""
        fact = (subject, predicate, obj)
        
        if fact not in self.facts:
            self.facts.add(fact)
            
            # Update indices
            self.subject_index[subject].add((predicate, obj))
            self.object_index[obj].add((subject, predicate))
            self.predicate_index[predicate].add((subject, obj))
    
    def add_entity(self, name: str, entity_type: str, **metadata) -> None:
        """Add an entity with metadata"""
        self.entities[name] = {
            "type": entity_type,
            **metadata
        }
    
    def get_facts_about(self, subject: str) -> List[Tuple[str, str, str]]:
        """Get all facts where subject is the subject"""
        facts = []
        for predicate, obj in self.subject_index.get(subject, []):
            facts.append((subject, predicate, obj))
        return facts
    
    def get_facts_with_object(self, obj: str) -> List[Tuple[str, str, str]]:
        """Get all facts where obj is the object"""
        facts = []
        for subject, predicate in self.object_index.get(obj, []):
            facts.append((subject, predicate, obj))
        return facts
    
    def get_facts_with_predicate(self, predicate: str) -> List[Tuple[str, str, str]]:
        """Get all facts with a specific predicate"""
        facts = []
        for subject, obj in self.predicate_index.get(predicate, []):
            facts.append((subject, predicate, obj))
        return facts
    
    def query(
        self,
        subject: Optional[str] = None,
        predicate: Optional[str] = None,
        obj: Optional[str] = None
    ) -> List[Tuple[str, str, str]]:
        """Query the knowledge graph with optional filters"""
        results = set(self.facts)
        
        if subject is not None:
            subject_facts = set(self.get_facts_about(subject))
            results = results.intersection(subject_facts)
        
        if predicate is not None:
            predicate_facts = set(self.get_facts_with_predicate(predicate))
            results = results.intersection(predicate_facts)
        
        if obj is not None:
            object_facts = set(self.get_facts_with_object(obj))
            results = results.intersection(object_facts)
        
        return list(results)
    
    def get_related_entities(self, entity: str, max_depth: int = 2) -> Set[str]:
        """Get all entities related to the given entity within max_depth hops"""
        related = set()
        current_level = {entity}
        
        for _ in range(max_depth):
            next_level = set()
            
            for ent in current_level:
                # Get entities connected as objects
                for _, obj in self.subject_index.get(ent, []):
                    if obj not in related:
                        next_level.add(obj)
                        related.add(obj)
                
                # Get entities connected as subjects
                for subj, _ in self.object_index.get(ent, []):
                    if subj not in related:
                        next_level.add(subj)
                        related.add(subj)
            
            current_level = next_level
            
            if not current_level:
                break
        
        return related
    
    def find_path(
        self,
        start: str,
        end: str,
        max_depth: int = 5
    ) -> Optional[List[Tuple[str, str, str]]]:
        """Find a path between two entities using BFS"""
        if start == end:
            return []
        
        # BFS to find shortest path
        queue = [(start, [])]
        visited = {start}
        
        while queue:
            current, path = queue.pop(0)
            
            if len(path) >= max_depth:
                continue
            
            # Explore neighbors
            for predicate, obj in self.subject_index.get(current, []):
                if obj == end:
                    return path + [(current, predicate, obj)]
                
                if obj not in visited:
                    visited.add(obj)
                    queue.append((obj, path + [(current, predicate, obj)]))
        
        return None  # No path found
    
    def get_entity_info(self, entity: str) -> Optional[Dict[str, Any]]:
        """Get metadata about an entity"""
        return self.entities.get(entity)
    
    def has_fact(self, subject: str, predicate: str, obj: str) -> bool:
        """Check if a fact exists in the knowledge graph"""
        return (subject, predicate, obj) in self.facts
    
    def remove_fact(self, subject: str, predicate: str, obj: str) -> bool:
        """Remove a fact from the knowledge graph"""
        fact = (subject, predicate, obj)
        
        if fact in self.facts:
            self.facts.remove(fact)
            
            # Update indices
            self.subject_index[subject].discard((predicate, obj))
            self.object_index[obj].discard((subject, predicate))
            self.predicate_index[predicate].discard((subject, obj))
            
            return True
        
        return False
    
    def get_statistics(self) -> Dict[str, int]:
        """Get statistics about the knowledge graph"""
        return {
            "num_facts": len(self.facts),
            "num_entities": len(self.entities),
            "num_unique_subjects": len(self.subject_index),
            "num_unique_predicates": len(self.predicate_index),
            "num_unique_objects": len(self.object_index)
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """Export knowledge graph to dictionary"""
        return {
            "facts": list(self.facts),
            "entities": self.entities
        }
    
    def from_dict(self, data: Dict[str, Any]) -> None:
        """Import knowledge graph from dictionary"""
        # Clear existing data
        self.facts.clear()
        self.subject_index.clear()
        self.object_index.clear()
        self.predicate_index.clear()
        self.entities.clear()
        
        # Import entities
        for name, metadata in data.get("entities", {}).items():
            entity_type = metadata.pop("type", "unknown")
            self.add_entity(name, entity_type, **metadata)
        
        # Import facts
        for subject, predicate, obj in data.get("facts", []):
            self.add_fact(subject, predicate, obj)
    
    def save_to_file(self, filepath: str) -> None:
        """Save knowledge graph to JSON file"""
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
    
    def load_from_file(self, filepath: str) -> None:
        """Load knowledge graph from JSON file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.from_dict(data)
    
    def __len__(self) -> int:
        """Return number of facts"""
        return len(self.facts)
    
    def __contains__(self, fact: Tuple[str, str, str]) -> bool:
        """Check if fact exists"""
        return fact in self.facts
    
    def __repr__(self) -> str:
        stats = self.get_statistics()
        return f"KnowledgeGraph(facts={stats['num_facts']}, entities={stats['num_entities']})"
