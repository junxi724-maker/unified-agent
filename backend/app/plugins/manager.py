"""
PluginManager class for the unified agent system

This class handles plugin management, including:
- Plugin discovery and loading
- Plugin lifecycle management
- Plugin API
- Plugin execution
"""

import os
import importlib.util
import sys
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Callable


class Plugin(ABC):
    """Base class for plugins"""
    
    @abstractmethod
    def get_name(self) -> str:
        """Get the plugin name"""
        pass
    
    @abstractmethod
    def get_description(self) -> str:
        """Get the plugin description"""
        pass
    
    @abstractmethod
    def initialize(self, config: Dict[str, Any]) -> bool:
        """Initialize the plugin"""
        pass
    
    @abstractmethod
    def shutdown(self) -> bool:
        """Shutdown the plugin"""
        pass
    
    @abstractmethod
    def get_commands(self) -> List[Dict[str, Any]]:
        """Get the plugin commands"""
        pass
    
    @abstractmethod
    async def execute_command(self, command: str, args: Dict[str, Any]) -> Any:
        """Execute a plugin command"""
        pass


class PluginManager:
    """Plugin manager for handling plugins"""
    
    def __init__(self, plugins_dir: str = "plugins"):
        """Initialize the plugin manager"""
        self.plugins_dir = plugins_dir
        self.plugins: Dict[str, Plugin] = {}
        self.commands: Dict[str, Dict[str, Any]] = {}
    
    def load_plugins(self) -> List[str]:
        """Load plugins from the plugins directory"""
        loaded_plugins = []
        
        # Create plugins directory if it doesn't exist
        if not os.path.exists(self.plugins_dir):
            os.makedirs(self.plugins_dir)
        
        # Load plugins from the plugins directory
        for item in os.listdir(self.plugins_dir):
            plugin_path = os.path.join(self.plugins_dir, item)
            if os.path.isdir(plugin_path):
                # Check if this is a plugin directory
                if os.path.exists(os.path.join(plugin_path, "__init__.py")):
                    try:
                        # Import the plugin
                        plugin_name = item
                        module_path = os.path.join(plugin_path, "__init__.py")
                        
                        # Create module spec
                        spec = importlib.util.spec_from_file_location(plugin_name, module_path)
                        if spec and spec.loader:
                            # Create module
                            module = importlib.util.module_from_spec(spec)
                            sys.modules[plugin_name] = module
                            
                            # Load the module
                            spec.loader.exec_module(module)
                            
                            # Get the plugin class
                            plugin_class = None
                            for name, obj in module.__dict__.items():
                                if isinstance(obj, type) and issubclass(obj, Plugin) and obj != Plugin:
                                    plugin_class = obj
                                    break
                            
                            if plugin_class:
                                # Create plugin instance
                                plugin = plugin_class()
                                
                                # Initialize the plugin
                                if plugin.initialize({}):
                                    # Register the plugin
                                    self.plugins[plugin.get_name()] = plugin
                                    
                                    # Register plugin commands
                                    for command in plugin.get_commands():
                                        command_name = command.get("name")
                                        if command_name:
                                            self.commands[command_name] = {
                                                "plugin": plugin.get_name(),
                                                "command": command
                                            }
                                    
                                    loaded_plugins.append(plugin.get_name())
                                    print(f"Loaded plugin: {plugin.get_name()}")
                    except Exception as e:
                        print(f"Failed to load plugin {item}: {str(e)}")
        
        return loaded_plugins
    
    def unload_plugins(self) -> List[str]:
        """Unload all plugins"""
        unloaded_plugins = []
        
        for plugin_name, plugin in self.plugins.items():
            try:
                if plugin.shutdown():
                    unloaded_plugins.append(plugin_name)
                    print(f"Unloaded plugin: {plugin_name}")
            except Exception as e:
                print(f"Failed to unload plugin {plugin_name}: {str(e)}")
        
        self.plugins.clear()
        self.commands.clear()
        
        return unloaded_plugins
    
    def get_plugins(self) -> List[Dict[str, Any]]:
        """Get all loaded plugins"""
        plugins_info = []
        for plugin_name, plugin in self.plugins.items():
            plugins_info.append({
                "name": plugin.get_name(),
                "description": plugin.get_description(),
                "commands": plugin.get_commands()
            })
        return plugins_info
    
    def get_commands(self) -> List[Dict[str, Any]]:
        """Get all available commands"""
        commands_info = []
        for command_name, command_info in self.commands.items():
            command = command_info["command"]
            command["plugin"] = command_info["plugin"]
            commands_info.append(command)
        return commands_info
    
    async def execute_command(self, command: str, args: Dict[str, Any]) -> Any:
        """Execute a command"""
        if command not in self.commands:
            raise ValueError(f"Command {command} not found")
        
        command_info = self.commands[command]
        plugin_name = command_info["plugin"]
        
        if plugin_name not in self.plugins:
            raise ValueError(f"Plugin {plugin_name} not found")
        
        plugin = self.plugins[plugin_name]
        return await plugin.execute_command(command, args)
    
    def get_plugin(self, plugin_name: str) -> Optional[Plugin]:
        """Get a plugin by name"""
        return self.plugins.get(plugin_name)
    
    def register_plugin(self, plugin: Plugin) -> bool:
        """Register a plugin"""
        try:
            if plugin.initialize({}):
                self.plugins[plugin.get_name()] = plugin
                
                # Register plugin commands
                for command in plugin.get_commands():
                    command_name = command.get("name")
                    if command_name:
                        self.commands[command_name] = {
                            "plugin": plugin.get_name(),
                            "command": command
                        }
                
                print(f"Registered plugin: {plugin.get_name()}")
                return True
            return False
        except Exception as e:
            print(f"Failed to register plugin: {str(e)}")
            return False
    
    def unregister_plugin(self, plugin_name: str) -> bool:
        """Unregister a plugin"""
        if plugin_name in self.plugins:
            try:
                plugin = self.plugins[plugin_name]
                if plugin.shutdown():
                    # Remove plugin commands
                    commands_to_remove = []
                    for command_name, command_info in self.commands.items():
                        if command_info["plugin"] == plugin_name:
                            commands_to_remove.append(command_name)
                    
                    for command_name in commands_to_remove:
                        del self.commands[command_name]
                    
                    # Remove the plugin
                    del self.plugins[plugin_name]
                    print(f"Unregistered plugin: {plugin_name}")
                    return True
            except Exception as e:
                print(f"Failed to unregister plugin {plugin_name}: {str(e)}")
        return False