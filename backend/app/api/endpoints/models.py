"""
Models API endpoints for the unified agent system
"""

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Any, Optional

from app.models.manager import ModelManager

# Create router
router = APIRouter()

# Response models
class ModelResponse(BaseModel):
    name: str
    provider: str
    description: str
    context_window: Optional[int] = None

class ModelsListResponse(BaseModel):
    models: List[ModelResponse]

# Dependency to get model manager
def get_model_manager() -> ModelManager:
    return ModelManager()

@router.get("/", response_model=ModelsListResponse)
async def get_models(
    model_manager: ModelManager = Depends(get_model_manager)
):
    """Get all available models"""
    try:
        models = await model_manager.get_available_models()
        return ModelsListResponse(
            models=[
                ModelResponse(
                    name=model["name"],
                    provider=model["provider"],
                    description=model.get("description", ""),
                    context_window=model.get("context_window")
                )
                for model in models
            ]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.get("/{model_name}/{provider}")
async def get_model_info(
    model_name: str,
    provider: str,
    model_manager: ModelManager = Depends(get_model_manager)
):
    """Get information about a specific model"""
    try:
        model_info = model_manager.get_model_info(model_name, provider)
        if not model_info:
            raise HTTPException(status_code=404, detail="Model not found")
        return model_info
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/validate")
async def validate_model(
    model_name: str,
    provider: str,
    model_manager: ModelManager = Depends(get_model_manager)
):
    """Validate that a model is available"""
    try:
        is_valid = await model_manager.validate_model(model_name, provider)
        return {"valid": is_valid}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))