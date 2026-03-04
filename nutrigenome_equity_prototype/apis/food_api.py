from fastapi import APIRouter, HTTPException, Depends, status
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field, validator
import numpy as np
import logging

from models.food_model import FoodRecommender

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

router = APIRouter()
food_recommender = FoodRecommender()

# Pydantic models for request/response validation
class NutritionInput(BaseModel):
    calories: float = Field(..., ge=0, description="Calories (kcal)")
    fat: float = Field(..., ge=0, description="Total fat content (g)")
    saturated_fat: float = Field(..., ge=0, description="Saturated fat content (g)")
    cholesterol: float = Field(..., ge=0, description="Cholesterol content (mg)")
    sodium: float = Field(..., ge=0, description="Sodium content (mg)")
    carbs: float = Field(..., ge=0, description="Carbohydrate content (g)")
    fiber: float = Field(..., ge=0, description="Dietary fiber content (g)")
    sugar: float = Field(..., ge=0, description="Sugar content (g)")
    protein: float = Field(..., ge=0, description="Protein content (g)")

class FoodRecommendationRequest(BaseModel):
    nutrition: NutritionInput
    ingredients: Optional[List[str]] = Field(
        default_factory=list,
        description="Optional list of ingredients to include in recipes"
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of recommendations to return (1-20)"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        None,
        description="Additional metadata to include in the response"
    )

class RecipeIngredient(BaseModel):
    name: str
    amount: Optional[float] = None
    unit: Optional[str] = None

class RecipeInstruction(BaseModel):
    step: int
    text: str

class RecipeNutrition(BaseModel):
    calories: float
    fat: float
    saturated_fat: float
    cholesterol: float
    sodium: float
    carbs: float
    fiber: float
    sugar: float
    protein: float

class RecipeRecommendation(BaseModel):
    id: int
    name: str
    description: Optional[str] = None
    ingredients: List[RecipeIngredient]
    instructions: List[RecipeInstruction]
    nutrition: RecipeNutrition
    cook_time: Optional[int] = None
    prep_time: Optional[int] = None
    servings: Optional[int] = None
    cuisine: Optional[str] = None
    meal_type: Optional[str] = None
    image_url: Optional[str] = None

class FoodRecommendationResponse(BaseModel):
    request_id: Optional[str] = None
    recommendations: List[Dict[str, Any]]
    metadata: Optional[Dict[str, Any]] = None

@router.post(
    "/recommend_food",
    response_model=FoodRecommendationResponse,
    summary="Get food recommendations",
    description="""
    Get personalized food recommendations based on nutritional requirements
    and optional ingredient preferences.
    """
)
async def get_food_recommendations(
    request: FoodRecommendationRequest,
    request_id: Optional[str] = None
):
    """
    Get food recommendations based on nutritional profile and preferences.
    """
    try:
        # Convert nutrition input to list in the correct order
        nutrition_values = [
            request.nutrition.calories,
            request.nutrition.fat,
            request.nutrition.saturated_fat,
            request.nutrition.cholesterol,
            request.nutrition.sodium,
            request.nutrition.carbs,
            request.nutrition.fiber,
            request.nutrition.sugar,
            request.nutrition.protein
        ]
        
        # Get recommendations
        recommendations = food_recommender.recommend(
            nutrition_values=nutrition_values,
            ingredients=request.ingredients,
            top_k=request.top_k
        )
        
        # Format response
        return {
            "request_id": request_id,
            "recommendations": recommendations,
            "metadata": request.metadata or {}
        }
        
    except Exception as e:
        logger.error(f"Error in get_food_recommendations: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error generating food recommendations: {str(e)}"
        )

@router.get(
    "/food_model_info",
    summary="Get information about the food recommendation model",
    description="Returns metadata about the food recommendation model"
)
async def get_model_info():
    """Get information about the food recommendation model."""
    try:
        return {
            "model_type": "k-Nearest Neighbors (k-NN)",
            "metric": "cosine_similarity",
            "nutrition_columns": food_recommender.get_nutrition_columns(),
            "description": "Content-based food recommender using nutritional profile similarity"
        }
    except Exception as e:
        logger.error(f"Error in get_model_info: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving model information: {str(e)}"
        )
