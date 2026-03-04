from fastapi import APIRouter, HTTPException, status, Depends
from pydantic import BaseModel, Field, validator
from typing import Dict, Any, Optional, List
import logging

from models.gender_model import get_gender_model

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

router = APIRouter()

# Pydantic models for request/response validation
class HormoneStage:
    NONE = 0
    ESTROGEN = 1
    TESTOSTERONE = 2

class NutritionRequest(BaseModel):
    """Request model for nutrition prediction."""
    age: int = Field(..., ge=0, le=120, description="Age in years")
    bmi: float = Field(..., gt=0, le=100, description="Body Mass Index (kg/m²)")
    assigned_sex: str = Field(..., description="Assigned sex at birth (male/female/other)")
    gender_identity: str = Field(..., description="Self-identified gender")
    hormone_stage: Optional[int] = Field(
        None,
        ge=0,
        le=2,
        description="Hormone therapy stage: 0=none, 1=estrogen, 2=testosterone"
    )
    height_m: Optional[float] = Field(
        None,
        gt=0,
        le=3,
        description="Height in meters (optional, used for more accurate calculations)"
    )
    activity_level: Optional[float] = Field(
        1.2,
        ge=1.0,
        le=2.5,
        description="Activity level multiplier (1.2=sentery, 1.375=light, 1.55=moderate, 1.725=active, 1.9=very active)"
    )
    metadata: Optional[Dict[str, Any]] = Field(
        None,
        description="Additional metadata to include in the response"
    )

    @validator('assigned_sex')
    def validate_sex(cls, v):
        v_lower = v.lower()
        if v_lower not in ['male', 'female', 'other']:
            raise ValueError("assigned_sex must be 'male', 'female', or 'other'")
        return v_lower

class NutritionResponse(BaseModel):
    """Response model for nutrition prediction."""
    protein: Dict[str, Any] = Field(..., description="Protein recommendations")
    calcium: Dict[str, Any] = Field(..., description="Calcium recommendations")
    metadata: Optional[Dict[str, Any]] = Field(
        None,
        description="Additional metadata from the request"
    )
    model_info: Dict[str, Any] = Field(
        ...,
        description="Information about the model used for prediction"
    )

@router.post(
    "/predict_nutrition",
    response_model=NutritionResponse,
    status_code=status.HTTP_200_OK,
    summary="Get personalized nutrition recommendations",
    description="""
    Get personalized nutrition recommendations based on gender identity,
    assigned sex, and other health metrics.
    
    This endpoint combines baseline calculations with machine learning
    predictions to provide accurate nutrition guidance.
    """
)
async def predict_nutrition(
    request: NutritionRequest,
    model: Any = Depends(get_gender_model)
):
    """
    Get personalized nutrition recommendations based on gender and health metrics.
    """
    try:
        # Convert request to dict for the model
        user_data = {
            'age': request.age,
            'BMI': request.bmi,
            'assigned_sex': request.assigned_sex,
            'gender_identity': request.gender_identity,
            'hormone_stage': request.hormone_stage or 0,
            'height_m': request.height_m or 1.7,
            'activity_level': request.activity_level
        }
        
        # Get prediction
        result = model.predict(user_data)
        
        # Prepare response
        return {
            "protein": {
                "value": result["protein_g"],
                "unit": "g/day",
                "description": "Recommended daily protein intake"
            },
            "calcium": {
                "value": result["calcium_mg"],
                "unit": "mg/day",
                "description": "Recommended daily calcium intake"
            },
            "metadata": request.metadata,
            "model_info": {
                "model_used": "gender_based_nutrition",
                "is_model_based": result["is_model_based"],
                "version": "1.0.0"
            }
        }
        
    except Exception as e:
        logger.error(f"Error in predict_nutrition: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error generating nutrition recommendations: {str(e)}"
        )

@router.get(
    "/model_info",
    summary="Get information about the gender-based nutrition model",
    description="Returns metadata about the model and its capabilities"
)
async def get_model_info(model: Any = Depends(get_gender_model)):
    """Get information about the gender-based nutrition model."""
    try:
        return {
            "model_type": "Gender-Based Nutrition Model",
            "description": "Provides personalized nutrition recommendations based on gender identity and health metrics",
            "features": [
                "age",
                "bmi",
                "assigned_sex",
                "gender_identity",
                "hormone_stage",
                "height_m",
                "activity_level"
            ],
            "outputs": ["protein_g", "calcium_mg"],
            "is_model_loaded": model.model is not None,
            "model_path": model.model_path
        }
    except Exception as e:
        logger.error(f"Error in get_model_info: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving model information: {str(e)}"
        )
