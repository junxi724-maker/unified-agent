"""
PlatformGateway class for the unified agent system

This class handles platform integration, including:
- Support for multiple messaging platforms
- Unified platform interface
- Real-time communication
- Event handling
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Callable
import asyncio
import json


class PlatformAdapter(ABC):
    """Base class for platform adapters"""
    
    @abstractmethod
    async def connect(self) -> bool:
        """Connect to the platform"""
        pass
    
    @abstractmethod
    async def disconnect(self) -> bool:
        """Disconnect from the platform"""
        pass
    
    @abstractmethod
    async def send_message(self, channel_id: str, message: str) -> bool:
        """Send a message to the platform"""
        pass
    
    @abstractmethod
    async def receive_message(self) -> Optional[Dict[str, Any]]:
        """Receive a message from the platform"""
        pass
    
    @abstractmethod
    def get_platform_name(self) -> str:
        """Get the platform name"""
        pass


class DiscordAdapter(PlatformAdapter):
    """Adapter for Discord platform"""
    
    def __init__(self, token: str):
        """Initialize the adapter"""
        self.token = token
        self.connected = False
    
    async def connect(self) -> bool:
        """Connect to Discord"""
        try:
            # In a real implementation, this would use discord.py
            print(f"Connecting to Discord with token: {self.token[:5]}...")
            self.connected = True
            return True
        except Exception as e:
            print(f"Failed to connect to Discord: {str(e)}")
            return False
    
    async def disconnect(self) -> bool:
        """Disconnect from Discord"""
        try:
            print("Disconnecting from Discord...")
            self.connected = False
            return True
        except Exception as e:
            print(f"Failed to disconnect from Discord: {str(e)}")
            return False
    
    async def send_message(self, channel_id: str, message: str) -> bool:
        """Send a message to Discord"""
        try:
            print(f"Sending message to Discord channel {channel_id}: {message}")
            return True
        except Exception as e:
            print(f"Failed to send message to Discord: {str(e)}")
            return False
    
    async def receive_message(self) -> Optional[Dict[str, Any]]:
        """Receive a message from Discord"""
        # In a real implementation, this would use discord.py's event system
        await asyncio.sleep(0.1)  # Simulate non-blocking
        return None
    
    def get_platform_name(self) -> str:
        """Get the platform name"""
        return "discord"


class TelegramAdapter(PlatformAdapter):
    """Adapter for Telegram platform"""
    
    def __init__(self, token: str):
        """Initialize the adapter"""
        self.token = token
        self.connected = False
    
    async def connect(self) -> bool:
        """Connect to Telegram"""
        try:
            # In a real implementation, this would use python-telegram-bot
            print(f"Connecting to Telegram with token: {self.token[:5]}...")
            self.connected = True
            return True
        except Exception as e:
            print(f"Failed to connect to Telegram: {str(e)}")
            return False
    
    async def disconnect(self) -> bool:
        """Disconnect from Telegram"""
        try:
            print("Disconnecting from Telegram...")
            self.connected = False
            return True
        except Exception as e:
            print(f"Failed to disconnect from Telegram: {str(e)}")
            return False
    
    async def send_message(self, channel_id: str, message: str) -> bool:
        """Send a message to Telegram"""
        try:
            print(f"Sending message to Telegram chat {channel_id}: {message}")
            return True
        except Exception as e:
            print(f"Failed to send message to Telegram: {str(e)}")
            return False
    
    async def receive_message(self) -> Optional[Dict[str, Any]]:
        """Receive a message from Telegram"""
        # In a real implementation, this would use python-telegram-bot's polling or webhook
        await asyncio.sleep(0.1)  # Simulate non-blocking
        return None
    
    def get_platform_name(self) -> str:
        """Get the platform name"""
        return "telegram"


class SlackAdapter(PlatformAdapter):
    """Adapter for Slack platform"""
    
    def __init__(self, token: str):
        """Initialize the adapter"""
        self.token = token
        self.connected = False
    
    async def connect(self) -> bool:
        """Connect to Slack"""
        try:
            # In a real implementation, this would use slack-sdk
            print(f"Connecting to Slack with token: {self.token[:5]}...")
            self.connected = True
            return True
        except Exception as e:
            print(f"Failed to connect to Slack: {str(e)}")
            return False
    
    async def disconnect(self) -> bool:
        """Disconnect from Slack"""
        try:
            print("Disconnecting from Slack...")
            self.connected = False
            return True
        except Exception as e:
            print(f"Failed to disconnect from Slack: {str(e)}")
            return False
    
    async def send_message(self, channel_id: str, message: str) -> bool:
        """Send a message to Slack"""
        try:
            print(f"Sending message to Slack channel {channel_id}: {message}")
            return True
        except Exception as e:
            print(f"Failed to send message to Slack: {str(e)}")
            return False
    
    async def receive_message(self) -> Optional[Dict[str, Any]]:
        """Receive a message from Slack"""
        # In a real implementation, this would use slack-sdk's event system
        await asyncio.sleep(0.1)  # Simulate non-blocking
        return None
    
    def get_platform_name(self) -> str:
        """Get the platform name"""
        return "slack"


class PlatformGateway:
    """Platform gateway for managing multiple platform connections"""
    
    def __init__(self):
        """Initialize the platform gateway"""
        self.adapters: Dict[str, PlatformAdapter] = {}
        self.message_handlers: List[Callable[[Dict[str, Any]], None]] = []
        self.running = False
        self.task: Optional[asyncio.Task] = None
    
    def register_adapter(self, platform: str, adapter: PlatformAdapter):
        """Register a platform adapter"""
        self.adapters[platform] = adapter
    
    def register_message_handler(self, handler: Callable[[Dict[str, Any]], None]):
        """Register a message handler"""
        self.message_handlers.append(handler)
    
    async def start(self):
        """Start the platform gateway"""
        self.running = True
        
        # Connect all adapters
        for platform, adapter in self.adapters.items():
            await adapter.connect()
        
        # Start message receiving loop
        self.task = asyncio.create_task(self._message_receiving_loop())
    
    async def stop(self):
        """Stop the platform gateway"""
        self.running = False
        
        # Stop message receiving loop
        if self.task:
            self.task.cancel()
            try:
                await self.task
            except asyncio.CancelledError:
                pass
        
        # Disconnect all adapters
        for platform, adapter in self.adapters.items():
            await adapter.disconnect()
    
    async def send_message(self, platform: str, channel_id: str, message: str) -> bool:
        """Send a message to a platform"""
        if platform not in self.adapters:
            print(f"Platform {platform} not registered")
            return False
        
        return await self.adapters[platform].send_message(channel_id, message)
    
    async def _message_receiving_loop(self):
        """Loop to receive messages from all platforms"""
        while self.running:
            for platform, adapter in self.adapters.items():
                message = await adapter.receive_message()
                if message:
                    # Add platform information to the message
                    message["platform"] = platform
                    
                    # Handle the message
                    for handler in self.message_handlers:
                        try:
                            handler(message)
                        except Exception as e:
                            print(f"Error handling message: {str(e)}")
            
            # Sleep to avoid busy looping
            await asyncio.sleep(0.1)
    
    def get_connected_platforms(self) -> List[str]:
        """Get list of connected platforms"""
        return list(self.adapters.keys())
    
    def is_platform_connected(self, platform: str) -> bool:
        """Check if a platform is connected"""
        return platform in self.adapters


def get_platform_adapter(platform: str, config: Dict[str, Any]) -> Optional[PlatformAdapter]:
    """Get a platform adapter for a given platform"""
    if platform == "discord":
        return DiscordAdapter(config.get("token", ""))
    elif platform == "telegram":
        return TelegramAdapter(config.get("token", ""))
    elif platform == "slack":
        return SlackAdapter(config.get("token", ""))
    else:
        return None