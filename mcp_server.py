"""
MCP Server for neuro-symbolic chat model
"""
import asyncio
import json
from typing import Any, Dict, List, Optional
from mcp.server import Server
from mcp.types import Resource, Tool, TextContent, ImageContent, EmbeddedResource
import mcp.server.stdio

from model import TransformerModel
from hybrid_model import HybridModel
from config import ModelConfig, GenerationConfig, MCPConfig
from utils import load_vocab, load_checkpoint


class NeuroSymbolicMCPServer:
    """MCP Server for neuro-symbolic chat model"""
    
    def __init__(self, model_path: Optional[str] = None, vocab_path: Optional[str] = None):
        self.server = Server("neurosymbolic-chat")
        self.mcp_config = MCPConfig()
        
        # Initialize model
        self.hybrid_model: Optional[HybridModel] = None
        self.model_path = model_path or "checkpoints/best_model.pt"
        self.vocab_path = vocab_path or "data/vocab.json"
        
        # Setup handlers
        self._setup_handlers()
    
    def _setup_handlers(self):
        """Setup MCP protocol handlers"""
        
        @self.server.list_resources()
        async def list_resources() -> List[Resource]:
            """List available resources"""
            return [
                Resource(
                    uri="knowledge://base",
                    name="Knowledge Base",
                    mimeType="application/json",
                    description="The symbolic knowledge base containing facts and entities"
                ),
                Resource(
                    uri="model://info",
                    name="Model Information",
                    mimeType="application/json",
                    description="Information about the neuro-symbolic model"
                ),
                Resource(
                    uri="conversation://history",
                    name="Conversation History",
                    mimeType="application/json",
                    description="History of the current conversation"
                )
            ]
        
        @self.server.read_resource()
        async def read_resource(uri: str) -> str:
            """Read a resource"""
            if not self.hybrid_model:
                return json.dumps({"error": "Model not initialized"})
            
            if uri == "knowledge://base":
                # Return knowledge base
                kb_data = self.hybrid_model.knowledge_graph.to_dict()
                return json.dumps(kb_data, indent=2)
            
            elif uri == "model://info":
                # Return model information
                stats = self.hybrid_model.get_statistics()
                return json.dumps(stats, indent=2)
            
            elif uri == "conversation://history":
                # Return conversation history
                history = self.hybrid_model.get_conversation_history()
                return json.dumps(history, indent=2)
            
            else:
                return json.dumps({"error": f"Unknown resource: {uri}"})
        
        @self.server.list_tools()
        async def list_tools() -> List[Tool]:
            """List available tools"""
            return [
                Tool(
                    name="chat",
                    description="Chat with the neuro-symbolic AI model",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "message": {
                                "type": "string",
                                "description": "The message to send to the AI"
                            },
                            "use_symbolic": {
                                "type": "boolean",
                                "description": "Whether to use symbolic reasoning (default: true)",
                                "default": True
                            }
                        },
                        "required": ["message"]
                    }
                ),
                Tool(
                    name="query_knowledge",
                    description="Query the knowledge base about an entity",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "entity": {
                                "type": "string",
                                "description": "The entity to query"
                            }
                        },
                        "required": ["entity"]
                    }
                ),
                Tool(
                    name="add_fact",
                    description="Add a new fact to the knowledge base",
                    inputSchema={
                        "type": "object",
                        "properties": {
                            "subject": {
                                "type": "string",
                                "description": "The subject of the fact"
                            },
                            "predicate": {
                                "type": "string",
                                "description": "The predicate/relationship"
                            },
                            "object": {
                                "type": "string",
                                "description": "The object of the fact"
                            }
                        },
                        "required": ["subject", "predicate", "object"]
                    }
                ),
                Tool(
                    name="explain",
                    description="Explain the reasoning behind the last response",
                    inputSchema={
                        "type": "object",
                        "properties": {}
                    }
                ),
                Tool(
                    name="get_statistics",
                    description="Get statistics about the model and knowledge base",
                    inputSchema={
                        "type": "object",
                        "properties": {}
                    }
                )
            ]
        
        @self.server.call_tool()
        async def call_tool(name: str, arguments: Dict[str, Any]) -> List[TextContent]:
            """Call a tool"""
            if not self.hybrid_model:
                return [TextContent(
                    type="text",
                    text="Error: Model not initialized. Please load a model first."
                )]
            
            if name == "chat":
                message = arguments.get("message", "")
                use_symbolic = arguments.get("use_symbolic", True)
                
                response = self.hybrid_model.generate_response(message, use_symbolic)
                
                return [TextContent(
                    type="text",
                    text=response["response"]
                )]
            
            elif name == "query_knowledge":
                entity = arguments.get("entity", "")
                result = self.hybrid_model.query_knowledge(entity)
                
                return [TextContent(
                    type="text",
                    text=json.dumps(result, indent=2)
                )]
            
            elif name == "add_fact":
                subject = arguments.get("subject", "")
                predicate = arguments.get("predicate", "")
                obj = arguments.get("object", "")
                
                success = self.hybrid_model.add_knowledge(subject, predicate, obj)
                
                if success:
                    return [TextContent(
                        type="text",
                        text=f"Successfully added fact: {subject} {predicate} {obj}"
                    )]
                else:
                    return [TextContent(
                        type="text",
                        text="Failed to add fact"
                    )]
            
            elif name == "explain":
                explanation = self.hybrid_model.explain_last_response()
                
                return [TextContent(
                    type="text",
                    text=explanation
                )]
            
            elif name == "get_statistics":
                stats = self.hybrid_model.get_statistics()
                
                return [TextContent(
                    type="text",
                    text=json.dumps(stats, indent=2)
                )]
            
            else:
                return [TextContent(
                    type="text",
                    text=f"Unknown tool: {name}"
                )]
    
    def initialize_model(self):
        """Initialize the hybrid model"""
        print("Loading vocabulary...")
        vocab = load_vocab(self.vocab_path)
        
        print("Creating model...")
        model_config = ModelConfig(vocab_size=len(vocab))
        model = TransformerModel(model_config)
        
        print(f"Loading checkpoint from {self.model_path}...")
        try:
            load_checkpoint(self.model_path, model)
        except FileNotFoundError:
            print("Warning: No checkpoint found. Using untrained model.")
        
        print("Initializing hybrid model...")
        self.hybrid_model = HybridModel(
            model=model,
            vocab=vocab,
            model_config=model_config,
            generation_config=GenerationConfig()
        )
        
        print("Model initialized successfully!")
    
    async def run(self):
        """Run the MCP server"""
        # Initialize model
        self.initialize_model()
        
        # Run server
        async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
            await self.server.run(
                read_stream,
                write_stream,
                self.server.create_initialization_options()
            )


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Run neuro-symbolic MCP server")
    parser.add_argument("--model", type=str, default="checkpoints/best_model.pt", help="Path to model checkpoint")
    parser.add_argument("--vocab", type=str, default="data/vocab.json", help="Path to vocabulary file")
    parser.add_argument("--test", action="store_true", help="Test mode - just initialize and exit")
    args = parser.parse_args()
    
    server = NeuroSymbolicMCPServer(model_path=args.model, vocab_path=args.vocab)
    
    if args.test:
        print("Test mode: Initializing model...")
        server.initialize_model()
        print("Model initialized successfully!")
        print("Test passed!")
    else:
        print("Starting MCP server...")
        asyncio.run(server.run())


if __name__ == "__main__":
    main()
