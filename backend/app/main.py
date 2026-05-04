#!/usr/bin/env python3
"""
Unified Agent Main Application

This is the main entry point for the unified agent system, combining the best features of Clawith and Hermes.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from app.api import router as api_router
from app.core.config import settings

# Create FastAPI application
app = FastAPI(
    title="Unified Agent API",
    version="0.1.0",
    description="Unified AI agent system combining Clawith and Hermes features"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API router
app.include_router(api_router, prefix="/api")

# Root endpoint
@app.get("/")
async def root():
    return {"message": "Unified Agent API", "version": "0.1.0"}

# Health check endpoint
@app.get("/health")
async def health_check():
    return {"status": "healthy"}

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG
    )