"""
Example plugin for the unified agent system

This is a simple plugin that demonstrates the plugin system usage.
"""

from app.plugins.manager import Plugin
from typing import Dict, Any, List


class ExamplePlugin(Plugin):
    """Example plugin"""
    
    def __init__(self):
        """Initialize the plugin"""
        self.name = "example"
        self.description = "Example plugin for demonstration"
        self.initialized = False
    
    def get_name(self) -> str:
        """Get the plugin name"""
        return self.name
    
    def get_description(self) -> str:
        """Get the plugin description"""
        return self.description
    
    def initialize(self, config: Dict[str, Any]) -> bool:
        """Initialize the plugin"""
        print(f"Initializing {self.name} plugin...")
        self.initialized = True
        return True
    
    def shutdown(self) -> bool:
        """Shutdown the plugin"""
        print(f"Shutting down {self.name} plugin...")
        self.initialized = False
        return True
    
    def get_commands(self) -> List[Dict[str, Any]]:
        """Get the plugin commands"""
        return [
            {
                "name": "example:hello",
                "description": "Say hello",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Name to greet"
                        }
                    },
                    "required": ["name"]
                }
            },
            {
                "name": "example:echo",
                "description": "Echo a message",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "message": {
                            "type": "string",
                            "description": "Message to echo"
                        }
                    },
                    "required": ["message"]
                }
            },
            {
                "name": "example:add",
                "description": "Add two numbers",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "a": {
                            "type": "number",
                            "description": "First number"
                        },
                        "b": {
                            "type": "number",
                            "description": "Second number"
                        }
                    },
                    "required": ["a", "b"]
                }
            }
        ]
    
    async def execute_command(self, command: str, args: Dict[str, Any]) -> Any:
        """Execute a plugin command"""
        if not self.initialized:
            return "Plugin not initialized"
        
        if command == "example:hello":
            name = args.get("name", "World")
            return f"Hello, {name}!"
        elif command == "example:echo":
            message = args.get("message", "")
            return f"Echo: {message}"
        elif command == "example:add":
            a = args.get("a", 0)
            b = args.get("b", 0)
            return f"{a} + {b} = {a + b}"
        else:
            return f"Unknown command: {command}"


# Export the plugin class
__all__ = ["ExamplePlugin"]