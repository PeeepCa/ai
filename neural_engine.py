"""
Neural inference engine for text generation
"""
import torch
import torch.nn.functional as F
from typing import List, Dict, Optional, Tuple
from model import TransformerModel
from config import ModelConfig, GenerationConfig
from utils import encode_text, decode_text


class NeuralEngine:
    """Neural inference engine for text generation and understanding"""
    
    def __init__(
        self,
        model: TransformerModel,
        vocab: Dict[str, int],
        config: ModelConfig,
        generation_config: Optional[GenerationConfig] = None
    ):
        self.model = model
        self.vocab = vocab
        self.config = config
        self.generation_config = generation_config or GenerationConfig()
        
        # Reverse vocabulary for decoding
        self.id_to_token = {v: k for k, v in vocab.items()}
        
        # Set model to eval mode
        self.model.eval()
    
    def generate(
        self,
        prompt: str,
        max_length: Optional[int] = None,
        temperature: Optional[float] = None,
        top_k: Optional[int] = None,
        top_p: Optional[float] = None
    ) -> Tuple[str, float]:
        """
        Generate text from prompt
        
        Returns:
            generated_text: The generated response
            confidence: Confidence score (0-1)
        """
        max_length = max_length or self.generation_config.max_length
        temperature = temperature or self.generation_config.temperature
        top_k = top_k or self.generation_config.top_k
        top_p = top_p or self.generation_config.top_p
        
        # Encode prompt
        input_ids = encode_text(prompt, self.vocab, add_special_tokens=True)
        input_tensor = torch.tensor([input_ids], dtype=torch.long)
        
        # Generate tokens
        generated_ids = []
        confidences = []
        
        with torch.no_grad():
            for _ in range(max_length):
                # Get model predictions
                logits, _ = self.model(input_tensor)
                next_token_logits = logits[0, -1, :]  # Last token predictions
                
                # Apply temperature
                next_token_logits = next_token_logits / temperature
                
                # Apply top-k filtering
                if top_k > 0:
                    indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                    next_token_logits[indices_to_remove] = -float('Inf')
                
                # Apply top-p (nucleus) filtering
                if top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    
                    # Remove tokens with cumulative probability above the threshold
                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0
                    
                    indices_to_remove = sorted_indices[sorted_indices_to_remove]
                    next_token_logits[indices_to_remove] = -float('Inf')
                
                # Sample from the filtered distribution
                probs = F.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                
                # Track confidence (probability of selected token)
                confidence = probs[next_token].item()
                confidences.append(confidence)
                
                # Stop if EOS token
                if next_token.item() == self.vocab["<EOS>"]:
                    break
                
                # Add to generated sequence
                generated_ids.append(next_token.item())
                
                # Update input for next iteration
                input_tensor = torch.cat([input_tensor, next_token.unsqueeze(0)], dim=1)
                
                # Prevent infinite loops
                if input_tensor.size(1) >= self.config.max_seq_length:
                    break
        
        # Decode generated text
        generated_text = decode_text(generated_ids, self.vocab)
        
        # Calculate average confidence
        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0
        
        return generated_text, avg_confidence
    
    def extract_entities(self, text: str) -> List[str]:
        """
        Extract entities from text using attention patterns
        This is a simplified version - in production, use NER models
        """
        # Encode text
        input_ids = encode_text(text, self.vocab, add_special_tokens=True)
        input_tensor = torch.tensor([input_ids], dtype=torch.long)
        
        with torch.no_grad():
            _, attention_weights = self.model(input_tensor)
        
        # Analyze attention patterns to find important tokens
        # Average attention across all heads and layers
        avg_attention = torch.stack([aw.mean(dim=1) for aw in attention_weights]).mean(dim=0)
        avg_attention = avg_attention[0]  # Remove batch dimension
        
        # Get tokens with high attention scores
        attention_scores = avg_attention.mean(dim=0)  # Average across query positions
        
        # Find peaks in attention
        threshold = attention_scores.mean() + attention_scores.std()
        important_indices = (attention_scores > threshold).nonzero(as_tuple=True)[0]
        
        # Extract corresponding tokens
        entities = []
        for idx in important_indices:
            if idx < len(input_ids):
                token_id = input_ids[idx]
                token = self.id_to_token.get(token_id, "")
                if token and token not in ["<PAD>", "<SOS>", "<EOS>", "<UNK>"]:
                    if token.isalnum() and len(token) > 2:  # Filter out short/punctuation
                        entities.append(token)
        
        return list(set(entities))  # Remove duplicates
    
    def classify_intent(self, text: str) -> Dict[str, float]:
        """
        Classify user intent from text
        Returns probabilities for different intent classes
        """
        # Simple keyword-based classification for demonstration
        # In production, train a classifier or use embeddings
        
        text_lower = text.lower()
        
        intents = {
            "greeting": 0.0,
            "question": 0.0,
            "statement": 0.0,
            "command": 0.0,
            "farewell": 0.0
        }
        
        # Greeting patterns
        greeting_words = ["hello", "hi", "hey", "greetings", "good morning", "good evening"]
        if any(word in text_lower for word in greeting_words):
            intents["greeting"] = 0.8
        
        # Question patterns
        question_words = ["what", "why", "how", "when", "where", "who", "can", "is", "are", "do", "does"]
        if any(text_lower.startswith(word) for word in question_words) or "?" in text:
            intents["question"] = 0.9
        
        # Command patterns
        command_words = ["please", "tell me", "show me", "explain", "describe"]
        if any(word in text_lower for word in command_words):
            intents["command"] = 0.7
        
        # Farewell patterns
        farewell_words = ["bye", "goodbye", "see you", "farewell", "exit", "quit"]
        if any(word in text_lower for word in farewell_words):
            intents["farewell"] = 0.8
        
        # Default to statement if no strong signal
        if max(intents.values()) < 0.5:
            intents["statement"] = 0.6
        
        # Normalize
        total = sum(intents.values())
        if total > 0:
            intents = {k: v / total for k, v in intents.items()}
        
        return intents
    
    def get_embeddings(self, text: str) -> torch.Tensor:
        """Get contextualized embeddings for text"""
        input_ids = encode_text(text, self.vocab, add_special_tokens=True)
        input_tensor = torch.tensor([input_ids], dtype=torch.long)
        
        embeddings = self.model.get_embeddings(input_tensor)
        return embeddings
    
    def compute_similarity(self, text1: str, text2: str) -> float:
        """Compute semantic similarity between two texts"""
        emb1 = self.get_embeddings(text1)
        emb2 = self.get_embeddings(text2)
        
        # Use mean pooling
        emb1_mean = emb1.mean(dim=1)
        emb2_mean = emb2.mean(dim=1)
        
        # Cosine similarity
        similarity = F.cosine_similarity(emb1_mean, emb2_mean, dim=-1)
        return similarity.item()
