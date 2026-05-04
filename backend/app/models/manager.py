"""
ModelManager class for the unified agent system

This class handles model management, including:
- Supporting multiple model providers
- Managing model adapters
- Routing requests to appropriate models
- Handling model-specific parameters
"""

from typing import Dict, Any, Optional, List
from app.models.adapters import get_adapter_for_provider
from app.core.config import settings


class ModelManager:
    """Model manager for handling multiple model providers"""
    
    def __init__(self):
        """Initialize the model manager"""
        self.adapters = {}
        self._initialize_adapters()
    
    def _initialize_adapters(self):
        """Initialize model adapters"""
        # Initialize adapters for supported providers
        providers = ["anthropic", "openai", "google", "mistral"]
        for provider in providers:
            try:
                adapter = get_adapter_for_provider(provider)
                if adapter:
                    self.adapters[provider] = adapter
            except Exception as e:
                print(f"Failed to initialize adapter for {provider}: {str(e)}")
    
    async def generate_response(
        self,
        history: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        model: str,
        provider: str
    ) -> Dict[str, Any]:
        """Generate a response from the model
        
        Args:
            history: The conversation history
            tools: Available tools
            model: The model to use
            provider: The provider to use
            
        Returns:
            Model response
        """
        # Get adapter for provider
        adapter = self.adapters.get(provider)
        if not adapter:
            raise ValueError(f"Provider {provider} is not supported")
        
        # Generate response
        return await adapter.generate_response(history, tools, model)
    
    async def get_available_models(self) -> List[Dict[str, Any]]:
        """Get available models from all providers
        
        Returns:
            List of available models
        """
        available_models = []
        for provider, adapter in self.adapters.items():
            try:
                models = await adapter.get_available_models()
                for model in models:
                    model["provider"] = provider
                    available_models.append(model)
            except Exception as e:
                print(f"Failed to get models for {provider}: {str(e)}")
        return available_models
    
    def get_model_info(self, model: str, provider: str) -> Optional[Dict[str, Any]]:
        """Get information about a model
        
        Args:
            model: The model name
            provider: The provider name
            
        Returns:
            Model information
        """
        adapter = self.adapters.get(provider)
        if not adapter:
            return None
        
        try:
            return adapter.get_model_info(model)
        except Exception as e:
            print(f"Failed to get model info for {model}: {str(e)}")
            return None
    
    async def validate_model(self, model: str, provider: str) -> bool:
        """Validate that a model is available
        
        Args:
            model: The model name
            provider: The provider name
            
        Returns:
            True if the model is available, False otherwise
        """
        adapter = self.adapters.get(provider)
        if not adapter:
            return False
        
        try:
            return await adapter.validate_model(model)
        except Exception as e:
            print(f"Failed to validate model {model}: {str(e)}")
            return False
    
    def get_default_model(self, provider: Optional[str] = None) -> str:
        """Get the default model for a provider
        
        Args:
            provider: The provider name
            
        Returns:
            Default model name
        """
        if provider == "anthropic":
            return "claude-opus-4.6"
        elif provider == "openai":
            return "gpt-4o"
        elif provider == "google":
            return "gemini-1.5-flash"
        elif provider == "mistral":
            return "mistral-large-latest"
        else:
            return settings.DEFAULT_MODEL
    
    def get_provider_for_model(self, model: str) -> Optional[str]:
        """Get the provider for a model
        
        Args:
            model: The model name
            
        Returns:
            Provider name
        """
        # Simple mapping based on model name
        if model.startswith("claude"):
            return "anthropic"
        elif model.startswith("gpt"):
            return "openai"
        elif model.startswith("gemini"):
            return "google"
        elif model.startswith("mistral"):
            return "mistral"
        else:
            return None