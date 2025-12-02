"""
Command-line chat interface for the neuro-symbolic model
"""
import os
import sys
from colorama import init, Fore, Style

from model import TransformerModel
from hybrid_model import HybridModel
from config import ModelConfig, GenerationConfig
from utils import load_vocab, load_checkpoint

# Initialize colorama for Windows
init()


class ChatInterface:
    """Interactive chat interface"""
    
    def __init__(self, model_path: str = "checkpoints/best_model.pt", vocab_path: str = "data/vocab_tinystories.json"):
        self.model_path = model_path
        self.vocab_path = vocab_path
        self.hybrid_model = None
        
        print(f"{Fore.CYAN}Neuro-Symbolic Chat Model{Style.RESET_ALL}")
        print("=" * 50)
        
        self._load_model()
    
    def _load_model(self):
        """Load the model"""
        print(f"{Fore.YELLOW}Loading model...{Style.RESET_ALL}")
        
        # Load vocabulary
        vocab = load_vocab(self.vocab_path)
        print(f"Vocabulary size: {len(vocab)}")
        
        # Create model
        model_config = ModelConfig(vocab_size=len(vocab))
        model = TransformerModel(model_config)
        
        # Load checkpoint
        try:
            load_checkpoint(self.model_path, model)
            print(f"{Fore.GREEN}Model loaded successfully!{Style.RESET_ALL}")
        except FileNotFoundError:
            print(f"{Fore.RED}Warning: No checkpoint found. Using untrained model.{Style.RESET_ALL}")
        
        # Initialize hybrid model
        self.hybrid_model = HybridModel(
            model=model,
            vocab=vocab,
            model_config=model_config,
            generation_config=GenerationConfig()
        )
        
        print(f"{Fore.GREEN}Ready to chat!{Style.RESET_ALL}\n")
    
    def print_help(self):
        """Print help message"""
        print(f"\n{Fore.CYAN}Available commands:{Style.RESET_ALL}")
        print("  /help     - Show this help message")
        print("  /stats    - Show model statistics")
        print("  /history  - Show conversation history")
        print("  /explain  - Explain the last response")
        print("  /clear    - Clear conversation history")
        print("  /query <entity> - Query knowledge about an entity")
        print("  /add <subject> <predicate> <object> - Add a fact")
        print("  /quit     - Exit the chat")
        print()
    
    def handle_command(self, command: str) -> bool:
        """Handle special commands. Returns True if should continue, False if should exit"""
        parts = command.split()
        cmd = parts[0].lower()
        
        if cmd == "/help":
            self.print_help()
        
        elif cmd == "/stats":
            stats = self.hybrid_model.get_statistics()
            print(f"\n{Fore.CYAN}Model Statistics:{Style.RESET_ALL}")
            print(f"  Conversation turns: {stats['conversation_turns']}")
            print(f"  Vocabulary size: {stats['neural_stats']['vocab_size']}")
            print(f"  Model parameters: {stats['neural_stats']['model_parameters']:,}")
            print(f"  Knowledge base facts: {stats['symbolic_stats']['knowledge_graph_stats']['num_facts']}")
            print(f"  Reasoning rules: {stats['symbolic_stats']['num_rules']}")
            print()
        
        elif cmd == "/history":
            history = self.hybrid_model.get_conversation_history()
            if not history:
                print(f"{Fore.YELLOW}No conversation history yet.{Style.RESET_ALL}\n")
            else:
                print(f"\n{Fore.CYAN}Conversation History:{Style.RESET_ALL}")
                for i, turn in enumerate(history, 1):
                    print(f"\n{Fore.GREEN}[{i}] User:{Style.RESET_ALL} {turn['user']}")
                    print(f"{Fore.BLUE}    Assistant:{Style.RESET_ALL} {turn['assistant']}")
                print()
        
        elif cmd == "/explain":
            explanation = self.hybrid_model.explain_last_response()
            print(f"\n{Fore.CYAN}Explanation:{Style.RESET_ALL}")
            print(explanation)
            print()
        
        elif cmd == "/clear":
            self.hybrid_model.clear_conversation_history()
            print(f"{Fore.GREEN}Conversation history cleared.{Style.RESET_ALL}\n")
        
        elif cmd == "/query":
            if len(parts) < 2:
                print(f"{Fore.RED}Usage: /query <entity>{Style.RESET_ALL}\n")
            else:
                entity = parts[1]
                result = self.hybrid_model.query_knowledge(entity)
                print(f"\n{Fore.CYAN}Knowledge about '{entity}':{Style.RESET_ALL}")
                
                if result["metadata"]:
                    print(f"  Type: {result['metadata'].get('type', 'unknown')}")
                    print(f"  Description: {result['metadata'].get('description', 'N/A')}")
                
                if result["facts"]:
                    print(f"  Facts:")
                    for subj, pred, obj in result["facts"]:
                        print(f"    - {subj} {pred} {obj}")
                else:
                    print(f"  {Fore.YELLOW}No facts found.{Style.RESET_ALL}")
                
                if result["related_entities"]:
                    print(f"  Related: {', '.join(list(result['related_entities'])[:5])}")
                print()
        
        elif cmd == "/add":
            if len(parts) < 4:
                print(f"{Fore.RED}Usage: /add <subject> <predicate> <object>{Style.RESET_ALL}\n")
            else:
                subject, predicate, obj = parts[1], parts[2], parts[3]
                success = self.hybrid_model.add_knowledge(subject, predicate, obj)
                if success:
                    print(f"{Fore.GREEN}Fact added: {subject} {predicate} {obj}{Style.RESET_ALL}\n")
                else:
                    print(f"{Fore.RED}Failed to add fact.{Style.RESET_ALL}\n")
        
        elif cmd == "/quit" or cmd == "/exit":
            return False
        
        else:
            print(f"{Fore.RED}Unknown command: {cmd}{Style.RESET_ALL}")
            print(f"Type /help for available commands.\n")
        
        return True
    
    def run(self):
        """Run the chat interface"""
        self.print_help()
        
        while True:
            try:
                # Get user input
                user_input = input(f"{Fore.GREEN}You: {Style.RESET_ALL}").strip()
                
                if not user_input:
                    continue
                
                # Handle commands
                if user_input.startswith("/"):
                    if not self.handle_command(user_input):
                        print(f"{Fore.CYAN}Goodbye!{Style.RESET_ALL}")
                        break
                    continue
                
                # Generate response
                print(f"{Fore.YELLOW}Thinking...{Style.RESET_ALL}", end="\r")
                
                response_obj = self.hybrid_model.generate_response(user_input)
                
                # Clear "Thinking..." message
                print(" " * 20, end="\r")
                
                # Display response
                print(f"{Fore.BLUE}Assistant: {Style.RESET_ALL}{response_obj['response']}")
                
                # Show metadata if verbose
                if response_obj.get("entities"):
                    print(f"{Fore.CYAN}  [Entities: {', '.join(response_obj['entities'])}]{Style.RESET_ALL}")
                
                print()
            
            except KeyboardInterrupt:
                print(f"\n{Fore.CYAN}Goodbye!{Style.RESET_ALL}")
                break
            
            except Exception as e:
                print(f"{Fore.RED}Error: {e}{Style.RESET_ALL}")
                print()


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Chat with the neuro-symbolic model")
    parser.add_argument("--model", type=str, default="checkpoints/best_model.pt", help="Path to model checkpoint")
    parser.add_argument("--vocab", type=str, default="data/vocab_tinystories.json", help="Path to vocabulary file")
    args = parser.parse_args()
    
    interface = ChatInterface(model_path=args.model, vocab_path=args.vocab)
    interface.run()


if __name__ == "__main__":
    main()
