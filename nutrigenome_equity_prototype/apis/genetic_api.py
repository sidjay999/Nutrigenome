from fastapi import APIRouter, HTTPException, Depends, status
from fastapi.responses import JSONResponse
from typing import Dict, Any, List, Optional
import pandas as pd
import numpy as np
import logging
from pydantic import BaseModel, Field

from models.genetic_model import GeneticFeaturesModel

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

router = APIRouter()
model = GeneticFeaturesModel()

# Pydantic models for request/response validation
class SNPData(BaseModel):
    rsid: str = Field(..., description="RSID of the SNP")
    genotype: str = Field(..., description="Genotype value (e.g., AA, AG, GG)")

class GeneticPredictionRequest(BaseModel):
    patient_id: str = Field(..., description="Unique patient identifier")
    snp_data: List[SNPData] = Field(..., description="List of SNP genotypes")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional metadata")

class GeneticPredictionResponse(BaseModel):
    patient_id: str
    prediction: int
    probability: Optional[float] = None
    risk_level: str
    risk_score: float
    interpretation: str
    recommendation: str
    significant_snps: List[Dict[str, Any]]
    metadata: Optional[Dict[str, Any]] = None

@router.post(
    "/predict_genetic_risk",
    response_model=GeneticPredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Predict genetic risk based on SNP data",
    description="""
    Predicts genetic risk based on provided SNP data.
    
    The endpoint accepts a list of SNP genotypes and returns a comprehensive
    risk assessment with personalized recommendations.
    
    Example input:
    ```json
    {
        "patient_id": "PATIENT_001",
        "snp_data": [
            {"rsid": "rs9939609", "genotype": "AT"},
            {"rsid": "rs1421085", "genotype": "CC"}
        ]
    }
    ```
    """
)
async def predict_genetic_risk(request: GeneticPredictionRequest):
    """
    Predict genetic risk based on SNP data with comprehensive interpretation.
    """
    try:
        # Convert SNP data to dictionary format
        snp_dict = {snp.rsid: snp.genotype for snp in request.snp_data}
        
        # Make prediction
        result = model.predict(snp_dict, return_proba=True)
        
        # Get significant SNPs (non-missing)
        significant_snps = [
            {"rsid": rsid, "genotype": genotype}
            for rsid, genotype in snp_dict.items()
            if genotype not in ['--', 'NA', ''] and rsid in model.feature_columns
        ]
        
        # Prepare response
        response = {
            "patient_id": request.patient_id,
            "prediction": result["prediction"],
            "probability": result.get("probability"),
            "risk_level": result["risk_level"],
            "risk_score": result.get("probability", 0.0) if result["prediction"] > 0 else 1.0 - result.get("probability", 0.0),
            "interpretation": result.get("interpretation", ""),
            "recommendation": result.get("recommendation", ""),
            "significant_snps": significant_snps,
            "metadata": request.metadata
        }
        
        logger.info(f"Prediction completed for patient {request.patient_id}")
        return response
        
    except Exception as e:
        logger.error(f"Error in predict_genetic_risk: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing genetic prediction: {str(e)}"
        )

@router.get(
    "/model_info",
    summary="Get information about the genetic model",
    description="Returns metadata about the loaded genetic model including feature information."
)
async def get_model_info():
    """Get detailed information about the loaded genetic model."""
    try:
        feature_importance = model.get_feature_importance()
        
        model_info = {
            "model_type": model.model.__class__.__name__,
            "n_features": len(model.feature_columns) if model.feature_columns else 0,
            "feature_columns": model.feature_columns[:20] + ["..."] if model.feature_columns else [],
            "top_features": feature_importance.to_dict(orient='records') if feature_importance is not None else []
        }
        
        return {
            "status": "success",
            "data": model_info
        }
    except Exception as e:
        logger.error(f"Error in get_model_info: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error retrieving model information: {str(e)}"
        )

@router.post(
    "/batch_predict",
    summary="Make predictions for multiple samples",
    description="Process multiple genetic samples in a single request.",
    response_model=List[GeneticPredictionResponse]
)
async def batch_predict(requests: List[GeneticPredictionRequest]):
    """
    Make predictions for multiple genetic samples in a batch.
    """
    try:
        results = []
        for request in requests:
            # Reuse the single prediction endpoint for each request
            response = await predict_genetic_risk(request)
            results.append(response)
        return results
    except Exception as e:
        logger.error(f"Error in batch_predict: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Error processing batch prediction: {str(e)}"
        )
