#!/usr/bin/env python3
"""
Performance test script for the unified agent system

This script tests the performance of various components of the unified agent system.
"""

import time
import asyncio
import random
from typing import Dict, Any, List

from app.core.context import ContextManager
from app.core.context_compressor import ContextCompressor
from app.models.manager import ModelManager
from app.plugins.manager import PluginManager
from app.skills.manager import SkillManager


async def test_context_compression():
    """Test context compression performance"""
    print("Testing context compression...")
    
    # Create test history
    history = []
    for i in range(100):
        history.append({
            "role": "user",
            "content": f"This is test message {i}. " * 10
        })
        history.append({
            "role": "assistant",
            "content": f"This is assistant response {i}. " * 10
        })
    
    compressor = ContextCompressor()
    
    # Test compression
    start_time = time.time()
    compressed = compressor.compress(history, "claude-opus-4.6", "anthropic")
    end_time = time.time()
    
    print(f"Compression time: {end_time - start_time:.4f} seconds")
    print(f"Original messages: {len(history)}")
    print(f"Compressed messages: {len(compressed)}")
    
    # Test compression evaluation
    evaluation = compressor.evaluate_compression(history, compressed)
    print(f"Compression ratio: {evaluation['compression_ratio']:.4f}")
    print(f"Retention rate: {evaluation['retention_rate']:.4f}")
    print(f"Quality score: {evaluation['quality_score']:.4f}")
    print()


async def test_model_manager():
    """Test model manager performance"""
    print("Testing model manager...")
    
    model_manager = ModelManager()
    
    # Test getting available models
    start_time = time.time()
    models = await model_manager.get_available_models()
    end_time = time.time()
    
    print(f"Model retrieval time: {end_time - start_time:.4f} seconds")
    print(f"Available models: {len(models)}")
    for model in models:
        print(f"  - {model['name']} ({model['provider']})")
    print()


async def test_plugin_manager():
    """Test plugin manager performance"""
    print("Testing plugin manager...")
    
    plugin_manager = PluginManager(plugins_dir="plugins")
    
    # Test loading plugins
    start_time = time.time()
    loaded_plugins = plugin_manager.load_plugins()
    end_time = time.time()
    
    print(f"Plugin loading time: {end_time - start_time:.4f} seconds")
    print(f"Loaded plugins: {len(loaded_plugins)}")
    for plugin in loaded_plugins:
        print(f"  - {plugin}")
    
    # Test executing a plugin command
    if loaded_plugins:
        start_time = time.time()
        result = await plugin_manager.execute_command(
            "example:hello",
            {"name": "Test"
        })
        end_time = time.time()
        print(f"Plugin command execution time: {end_time - start_time:.4f} seconds")
        print(f"Command result: {result}")
    print()


async def test_skill_manager():
    """Test skill manager performance"""
    print("Testing skill manager...")
    
    skill_manager = SkillManager(skills_dir="skills")
    
    # Test loading skills
    start_time = time.time()
    loaded_skills = skill_manager.load_skills()
    end_time = time.time()
    
    print(f"Skill loading time: {end_time - start_time:.4f} seconds")
    print(f"Loaded skills: {len(loaded_skills)}")
    for skill in loaded_skills:
        print(f"  - {skill}")
    
    # Test executing a skill
    if loaded_skills:
        start_time = time.time()
        result = await skill_manager.execute_skill(
            "calculator",
            "What is 123 + 456?",
            {}
        )
        end_time = time.time()
        print(f"Skill execution time: {end_time - start_time:.4f} seconds")
        print(f"Skill result: {result}")
    print()


async def test_agent_performance():
    """Test agent performance"""
    print("Testing agent performance...")
    
    agent = AIAgent()
    
    # Test sending a message
    test_message = "Hello, what's the weather like today?"
    
    start_time = time.time()
    response = await agent.send_message(test_message)
    end_time = time.time()
    
    print(f"Message processing time: {end_time - start_time:.4f} seconds")
    print(f"Session ID: {response['session_id']}")
    print(f"Model used: {response['model']} ({response['provider']})")
    print(f"Response length: {len(response['response'])} characters")
    print()


async def test_concurrent_requests():
    """Test concurrent requests performance"""
    print("Testing concurrent requests...")
    
    agent = AIAgent()
    test_messages = [
        "What's the capital of France?",
        "Calculate 123 * 456",
        "Tell me a joke",
        "What's the weather like in New York?",
        "Write a short poem"
    ]
    
    # Test sequential requests
    print("Sequential requests:")
    start_time = time.time()
    for message in test_messages:
        await agent.send_message(message)
    end_time = time.time()
    print(f"Sequential time: {end_time - start_time:.4f} seconds")
    
    # Test concurrent requests
    print("Concurrent requests:")
    start_time = time.time()
    tasks = [agent.send_message(message) for message in test_messages]
    await asyncio.gather(*tasks)
    end_time = time.time()
    print(f"Concurrent time: {end_time - start_time:.4f} seconds")
    print()


async def main():
    """Main test function"""
    print("=== Unified Agent Performance Test ===")
    print()
    
    await test_context_compression()
    await test_model_manager()
    await test_plugin_manager()
    await test_skill_manager()
    
    print("=== Test Completed ===")


if __name__ == "__main__":
    asyncio.run(main())