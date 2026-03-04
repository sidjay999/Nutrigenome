import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
from pathlib import Path

class GenderBasedNutritionModel:
    """
    Gender-based nutrition model that provides personalized nutrition recommendations
    based on gender identity, assigned sex, and other health metrics.
    """
    
    def __init__(self, model_path: str = None):
        """
        Initialize the gender-based nutrition model.
        
        Args:
            model_path: Path to the trained model file (default: models/gender_nutrition_model.pkl)
        """
        self.model = None
        self.scaler = None
        self.features = None
        self.label_encoders = {}
        self._is_initialized = False
        
        # Default model path if not provided
        if model_path is None:
            base_dir = Path(__file__).parent.parent
            model_path = str(base_dir / "models_saved" / "gender_nutrition_model.pkl")
        
        self.model_path = model_path
        if self._load_model():
            self._is_initialized = True
    
    def _load_model(self):
        """Load the trained model and related artifacts."""
        try:
            if os.path.exists(self.model_path):
                model_data = joblib.load(self.model_path)
                self.model = model_data.get("model")
                self.scaler = model_data.get("scaler")
                self.features = model_data.get("features", [])
                self.label_encoders = model_data.get("label_encoders", {})
                return True
        except Exception as e:
            print(f"Warning: Could not load gender model from {self.model_path}: {str(e)}")
        return False
    
    def is_initialized(self) -> bool:
        """Check if the model is properly initialized."""
        return self._is_initialized and self.model is not None
        
    def calculate_protein_needs(self, user_data: Dict[str, Any]) -> float:
        """
        Calculate baseline protein needs based on user data.
        
        Args:
            user_data: Dictionary containing user information
            
        Returns:
            float: Recommended protein intake in grams
        """
        # Default values
        bmi = user_data.get('BMI', 22.0)  # Default BMI if not provided
        height_m = user_data.get('height_m', 1.7)  # Default height in meters
        weight_kg = bmi * (height_m ** 2)
        
        # Base protein needs: 0.8g per kg for sedentary adults, up to 2.2g/kg for athletes
        protein_multiplier = 1.2  # Default for general population
        
        # Adjust based on gender and hormone status
        assigned_sex = user_data.get('assigned_sex', '').lower()
        gender_identity = str(user_data.get('gender_identity', '')).lower()
        
        if 'male' in assigned_sex or 'male' in gender_identity:
            protein_multiplier = 1.4  # Slightly higher for males
        
        if user_data.get('hormone_stage') == 2:  # Testosterone stage
            protein_multiplier = 1.6  # Higher for those on testosterone
        
        return max(weight_kg * protein_multiplier, 50)  # Minimum 50g protein
    
    def calculate_calcium_needs(self, user_data: Dict[str, Any]) -> float:
        """
        Calculate baseline calcium needs based on user data.
        
        Args:
            user_data: Dictionary containing user information
            
        Returns:
            float: Recommended calcium intake in mg
        """
        age = user_data.get('age', 30)  # Default age if not provided
        assigned_sex = user_data.get('assigned_sex', '').lower()
        gender_identity = str(user_data.get('gender_identity', '')).lower()
        
        # Standard calcium recommendations in mg/day
        if age <= 18:
            return 1300
        elif age <= 50:
            if 'female' in assigned_sex or 'female' in gender_identity:
                return 1000
            return 1000  # 1000mg for adult males
        else:  # 51+ years
            if 'female' in assigned_sex or 'female' in gender_identity:
                return 1200  # Higher for post-menopausal women
            return 1000
    
    def predict(self, user_data: Dict[str, Any]) -> Dict[str, float]:
        """
        Predict nutrition needs based on user data.
        
        Args:
            user_data: Dictionary containing user information with keys:
                - age: int
                - BMI: float
                - assigned_sex: str (male/female/other)
                - gender_identity: str
                - hormone_stage: Optional[int] (1=estrogen, 2=testosterone, 0/None=not specified)
                - height_m: Optional[float] (height in meters, defaults to 1.7m)
                
        Returns:
            Dict containing:
                - protein_g: Recommended protein intake in grams
                - calcium_mg: Recommended calcium intake in mg
                - is_model_based: bool indicating if prediction used the ML model
        """
        # Calculate baseline values
        baseline_protein = self.calculate_protein_needs(user_data)
        baseline_calcium = self.calculate_calcium_needs(user_data)
        
        # If model is not available, return baseline values
        if not self.model or not self.scaler or not self.features:
            return {
                "protein_g": round(baseline_protein, 2),
                "calcium_mg": round(baseline_calcium, 2),
                "is_model_based": False
            }
        
        try:
            # Prepare input data for the model
            input_df = pd.DataFrame([user_data])
            
            # Ensure all required features are present
            for feature in self.features:
                if feature not in input_df.columns:
                    # Set default values for missing features
                    if feature == 'age':
                        input_df[feature] = 30
                    elif feature == 'BMI':
                        input_df[feature] = 22.0
                    else:
                        input_df[feature] = 0
            
            # Reorder columns to match training data
            input_df = input_df[self.features]
            
            # Encode categorical variables if needed
            for col, le in self.label_encoders.items():
                if col in input_df.columns and input_df[col].dtype == 'object':
                    input_df[col] = input_df[col].apply(lambda x: le.transform([str(x)])[0] if str(x) in le.classes_ else -1)
            
            # Scale input
            input_scaled = self.scaler.transform(input_df)
            
            # Make prediction
            pred = self.model.predict(input_scaled)
            
            # Blend baseline with model prediction (50-50 weight)
            protein = (baseline_protein + pred[0][0]) / 2
            calcium = (baseline_calcium + pred[0][1]) / 2
            
            return {
                "protein_g": round(float(protein), 2),
                "calcium_mg": round(float(calcium), 2),
                "is_model_based": True
            }
            
        except Exception as e:
            print(f"Warning: Error in model prediction: {str(e)}")
            # Fall back to baseline if model prediction fails
            return {
                "protein_g": round(baseline_protein, 2),
                "calcium_mg": round(baseline_calcium, 2),
                "is_model_based": False
            }

# Singleton instance
gender_model = GenderBasedNutritionModel()

def get_gender_model() -> GenderBasedNutritionModel:
    """Get the singleton instance of the gender model."""
    return gender_model
