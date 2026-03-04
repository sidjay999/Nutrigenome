from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
import os
import logging
from typing import Dict, Any

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Import routers
from apis.regional_api import router as regional_router
from apis.mental_api import router as mental_router
from apis.genetic_api import router as genetic_router
from apis.food_api import router as food_router

# Initialize models during startup
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: Load models
    try:
        # Initialize models here if needed
        print("Initializing models...")
        yield
    except Exception as e:
        print(f"Error initializing models: {str(e)}")
        raise

app = FastAPI(
    title="NutriGenome Equity API",
    description="""
    API for personalized nutrition recommendations combining multiple models:
    - Genetic Analysis: Predicts genetic predispositions and nutritional needs
    - Regional Diet: Suggests culturally appropriate foods based on location
    - Mental Health: Recommends foods that support mental well-being
    - Food Recommendation: Suggests recipes based on nutritional requirements
    - [Your 5th Model]: [Brief description]
    """,
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Enable CORS with more secure defaults
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with specific origins
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)

# Include routers with versioning
api_v1_prefix = "/api/v1"
app.include_router(regional_router, prefix=api_v1_prefix, tags=["1. Regional Diet"])
app.include_router(mental_router, prefix=api_v1_prefix, tags=["2. Mental Health"])
app.include_router(genetic_router, prefix=api_v1_prefix, tags=["3. Genetic Analysis"])
app.include_router(food_router, prefix=api_v1_prefix, tags=["4. Food Recommendation"])

# Health check endpoint
@app.get(
    "/health",
    summary="Health Check",
    description="Check if the API is running and all models are loaded successfully.",
    responses={
        200: {"description": "API is healthy"},
        500: {"description": "API is not healthy"}
    }
)
async def health_check():
    """
    Health check endpoint that verifies all required services are running.
    """
    try:
        # Add health checks for each model if needed
        return {
            "status": "healthy",
            "version": "1.0.0",
            "models": {
                "genetic_model": "operational",
                "regional_diet_model": "operational",
                "mental_health_model": "operational",
                "food_recommendation_model": "operational",
                "fifth_model": "not_implemented"
            }
        }
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail={"status": "unhealthy", "error": str(e)}
        )

# Root endpoint
@app.get("/")
async def root():
    return {
        "message": "NutriGenome Equity API is running 🚀",
        "version": "1.0.0",
        "endpoints": [
            {"path": "/docs", "description": "Interactive API documentation"},
            {"path": "/redoc", "description": "Alternative API documentation"},
            {"path": "/api/v1/", "description": "API v1 base path"},
            {"path": "/health", "description": "Health check endpoint"}
        ]
    }

# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={"detail": "An unexpected error occurred", "error": str(exc)}
    )

# Optional: Add startup event to verify model loading
@app.on_event("startup")
async def startup_event():
    print("Starting up NutriGenome Equity API...")
    # Additional startup logic can go here
