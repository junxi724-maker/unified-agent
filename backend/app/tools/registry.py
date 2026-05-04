"""
ToolRegistry class for the unified agent system

This class handles tool registration and execution.
"""

from typing import Dict, Any, List, Callable
import asyncio


class ToolRegistry:
    """Tool registry for handling tools"""
    
    def __init__(self):
        """Initialize the tool registry"""
        self.tools: Dict[str, Dict[str, Any]] = {}
    
    def register_tool(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        handler: Callable
    ):
        """Register a tool"""
        self.tools[name] = {
            "name": name,
            "description": description,
            "parameters": parameters,
            "handler": handler
        }
    
    def get_tools(self) -> List[Dict[str, Any]]:
        """Get all registered tools"""
        return [
            {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["parameters"]
            }
            for tool in self.tools.values()
        ]
    
    async def execute_tool(self, tool_name: str, args: Dict[str, Any]) -> Any:
        """Execute a tool"""
        if tool_name not in self.tools:
            raise ValueError(f"Tool {tool_name} not found")
        
        tool = self.tools[tool_name]
        handler = tool["handler"]
        
        # Check if handler is async
        if asyncio.iscoroutinefunction(handler):
            return await handler(args)
        else:
            # Run sync handler in a thread
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, handler, args)