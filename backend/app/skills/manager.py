"""
SkillManager class for the unified agent system

This class handles skill management, including:
- Skill discovery and loading
- Skill lifecycle management
- Skill execution
- Skill dependency management
"""

import os
import importlib.util
import sys
from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional


class Skill(ABC):
    """Base class for skills"""
    
    @abstractmethod
    def get_name(self) -> str:
        """Get the skill name"""
        pass
    
    @abstractmethod
    def get_description(self) -> str:
        """Get the skill description"""
        pass
    
    @abstractmethod
    def get_categories(self) -> List[str]:
        """Get the skill categories"""
        pass
    
    @abstractmethod
    def initialize(self, config: Dict[str, Any]) -> bool:
        """Initialize the skill"""
        pass
    
    @abstractmethod
    def shutdown(self) -> bool:
        """Shutdown the skill"""
        pass
    
    @abstractmethod
    async def execute(self, task: str, context: Dict[str, Any]) -> Any:
        """Execute the skill"""
        pass
    
    def get_dependencies(self) -> List[str]:
        """Get the skill dependencies"""
        return []


class SkillManager:
    """Skill manager for handling skills"""
    
    def __init__(self, skills_dir: str = "skills"):
        """Initialize the skill manager"""
        self.skills_dir = skills_dir
        self.skills: Dict[str, Skill] = {}
        self.categories: Dict[str, List[str]] = {}
    
    def load_skills(self) -> List[str]:
        """Load skills from the skills directory"""
        loaded_skills = []
        
        # Create skills directory if it doesn't exist
        if not os.path.exists(self.skills_dir):
            os.makedirs(self.skills_dir)
        
        # Load skills from the skills directory
        for item in os.listdir(self.skills_dir):
            skill_path = os.path.join(self.skills_dir, item)
            if os.path.isdir(skill_path):
                # Check if this is a skill directory
                if os.path.exists(os.path.join(skill_path, "__init__.py")):
                    try:
                        # Import the skill
                        skill_name = item
                        module_path = os.path.join(skill_path, "__init__.py")
                        
                        # Create module spec
                        spec = importlib.util.spec_from_file_location(skill_name, module_path)
                        if spec and spec.loader:
                            # Create module
                            module = importlib.util.module_from_spec(spec)
                            sys.modules[skill_name] = module
                            
                            # Load the module
                            spec.loader.exec_module(module)
                            
                            # Get the skill class
                            skill_class = None
                            for name, obj in module.__dict__.items():
                                if isinstance(obj, type) and issubclass(obj, Skill) and obj != Skill:
                                    skill_class = obj
                                    break
                            
                            if skill_class:
                                # Create skill instance
                                skill = skill_class()
                                
                                # Check dependencies
                                dependencies = skill.get_dependencies()
                                if all(dep in self.skills for dep in dependencies):
                                    # Initialize the skill
                                    if skill.initialize({}):
                                        # Register the skill
                                        self.skills[skill.get_name()] = skill
                                        
                                        # Register skill categories
                                        for category in skill.get_categories():
                                            if category not in self.categories:
                                                self.categories[category] = []
                                            self.categories[category].append(skill.get_name())
                                        
                                        loaded_skills.append(skill.get_name())
                                        print(f"Loaded skill: {skill.get_name()}")
                                    else:
                                        print(f"Failed to initialize skill: {skill_name}")
                                else:
                                    print(f"Failed to load skill {skill_name}: missing dependencies")
                    except Exception as e:
                        print(f"Failed to load skill {item}: {str(e)}")
        
        return loaded_skills
    
    def unload_skills(self) -> List[str]:
        """Unload all skills"""
        unloaded_skills = []
        
        for skill_name, skill in self.skills.items():
            try:
                if skill.shutdown():
                    unloaded_skills.append(skill_name)
                    print(f"Unloaded skill: {skill_name}")
            except Exception as e:
                print(f"Failed to unload skill {skill_name}: {str(e)}")
        
        self.skills.clear()
        self.categories.clear()
        
        return unloaded_skills
    
    def get_skills(self) -> List[Dict[str, Any]]:
        """Get all loaded skills"""
        skills_info = []
        for skill_name, skill in self.skills.items():
            skills_info.append({
                "name": skill.get_name(),
                "description": skill.get_description(),
                "categories": skill.get_categories(),
                "dependencies": skill.get_dependencies()
            })
        return skills_info
    
    def get_skills_by_category(self, category: str) -> List[Dict[str, Any]]:
        """Get skills by category"""
        if category not in self.categories:
            return []
        
        skills_info = []
        for skill_name in self.categories[category]:
            if skill_name in self.skills:
                skill = self.skills[skill_name]
                skills_info.append({
                    "name": skill.get_name(),
                    "description": skill.get_description(),
                    "categories": skill.get_categories(),
                    "dependencies": skill.get_dependencies()
                })
        return skills_info
    
    def get_categories(self) -> List[str]:
        """Get all skill categories"""
        return list(self.categories.keys())
    
    async def execute_skill(self, skill_name: str, task: str, context: Dict[str, Any]) -> Any:
        """Execute a skill"""
        if skill_name not in self.skills:
            raise ValueError(f"Skill {skill_name} not found")
        
        skill = self.skills[skill_name]
        return await skill.execute(task, context)
    
    def get_skill(self, skill_name: str) -> Optional[Skill]:
        """Get a skill by name"""
        return self.skills.get(skill_name)
    
    def register_skill(self, skill: Skill) -> bool:
        """Register a skill"""
        try:
            # Check dependencies
            dependencies = skill.get_dependencies()
            if all(dep in self.skills for dep in dependencies):
                if skill.initialize({}):
                    # Register the skill
                    self.skills[skill.get_name()] = skill
                    
                    # Register skill categories
                    for category in skill.get_categories():
                        if category not in self.categories:
                            self.categories[category] = []
                        self.categories[category].append(skill.get_name())
                    
                    print(f"Registered skill: {skill.get_name()}")
                    return True
                else:
                    print(f"Failed to initialize skill: {skill.get_name()}")
            else:
                print(f"Failed to register skill {skill.get_name()}: missing dependencies")
        except Exception as e:
            print(f"Failed to register skill: {str(e)}")
        return False
    
    def unregister_skill(self, skill_name: str) -> bool:
        """Unregister a skill"""
        if skill_name in self.skills:
            try:
                skill = self.skills[skill_name]
                if skill.shutdown():
                    # Remove from categories
                    for category, skills in self.categories.items():
                        if skill_name in skills:
                            skills.remove(skill_name)
                            if not skills:
                                del self.categories[category]
                    
                    # Remove the skill
                    del self.skills[skill_name]
                    print(f"Unregistered skill: {skill_name}")
                    return True
            except Exception as e:
                print(f"Failed to unregister skill {skill_name}: {str(e)}")
        return False