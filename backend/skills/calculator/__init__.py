"""
Calculator skill for the unified agent system

This skill provides basic calculator functionality.
"""

from app.skills.manager import Skill
from typing import Dict, Any, List


class CalculatorSkill(Skill):
    """Calculator skill"""
    
    def __init__(self):
        """Initialize the skill"""
        self.name = "calculator"
        self.description = "Basic calculator functionality"
        self.categories = ["productivity", "utility"]
        self.initialized = False
    
    def get_name(self) -> str:
        """Get the skill name"""
        return self.name
    
    def get_description(self) -> str:
        """Get the skill description"""
        return self.description
    
    def get_categories(self) -> List[str]:
        """Get the skill categories"""
        return self.categories
    
    def initialize(self, config: Dict[str, Any]) -> bool:
        """Initialize the skill"""
        print(f"Initializing {self.name} skill...")
        self.initialized = True
        return True
    
    def shutdown(self) -> bool:
        """Shutdown the skill"""
        print(f"Shutting down {self.name} skill...")
        self.initialized = False
        return True
    
    async def execute(self, task: str, context: Dict[str, Any]) -> Any:
        """Execute the skill"""
        if not self.initialized:
            return "Skill not initialized"
        
        # Parse the task to extract mathematical operation
        task = task.lower()
        
        # Try to detect operation type
        if "add" in task or "plus" in task or "+" in task:
            return await self._add(task, context)
        elif "subtract" in task or "minus" in task or "-" in task:
            return await self._subtract(task, context)
        elif "multiply" in task or "times" in task or "*" in task:
            return await self._multiply(task, context)
        elif "divide" in task or "/" in task:
            return await self._divide(task, context)
        elif "power" in task or "^" in task:
            return await self._power(task, context)
        else:
            return "I can help with basic calculations like addition, subtraction, multiplication, division, and power operations."
    
    async def _add(self, task: str, context: Dict[str, Any]) -> str:
        """Handle addition"""
        try:
            # Extract numbers from task
            numbers = self._extract_numbers(task)
            if len(numbers) >= 2:
                result = sum(numbers)
                return f"{numbers[0]} + {numbers[1]} = {result}"
            else:
                return "Please provide at least two numbers to add."
        except Exception as e:
            return f"Error: {str(e)}"
    
    async def _subtract(self, task: str, context: Dict[str, Any]) -> str:
        """Handle subtraction"""
        try:
            # Extract numbers from task
            numbers = self._extract_numbers(task)
            if len(numbers) >= 2:
                result = numbers[0] - numbers[1]
                return f"{numbers[0]} - {numbers[1]} = {result}"
            else:
                return "Please provide at least two numbers to subtract."
        except Exception as e:
            return f"Error: {str(e)}"
    
    async def _multiply(self, task: str, context: Dict[str, Any]) -> str:
        """Handle multiplication"""
        try:
            # Extract numbers from task
            numbers = self._extract_numbers(task)
            if len(numbers) >= 2:
                result = 1
                for num in numbers:
                    result *= num
                return f"{' * '.join(map(str, numbers))} = {result}"
            else:
                return "Please provide at least two numbers to multiply."
        except Exception as e:
            return f"Error: {str(e)}"
    
    async def _divide(self, task: str, context: Dict[str, Any]) -> str:
        """Handle division"""
        try:
            # Extract numbers from task
            numbers = self._extract_numbers(task)
            if len(numbers) >= 2:
                if numbers[1] == 0:
                    return "Error: Division by zero"
                result = numbers[0] / numbers[1]
                return f"{numbers[0]} / {numbers[1]} = {result}"
            else:
                return "Please provide at least two numbers to divide."
        except Exception as e:
            return f"Error: {str(e)}"
    
    async def _power(self, task: str, context: Dict[str, Any]) -> str:
        """Handle power operation"""
        try:
            # Extract numbers from task
            numbers = self._extract_numbers(task)
            if len(numbers) >= 2:
                result = numbers[0] ** numbers[1]
                return f"{numbers[0]} ^ {numbers[1]} = {result}"
            else:
                return "Please provide a base and exponent for power operation."
        except Exception as e:
            return f"Error: {str(e)}"
    
    def _extract_numbers(self, text: str) -> List[float]:
        """Extract numbers from text"""
        import re
        numbers = re.findall(r'-?\d+\.?\d*', text)
        return [float(num) for num in numbers]


# Export the skill class
__all__ = ["CalculatorSkill"]