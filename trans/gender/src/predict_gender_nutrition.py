import joblib
import numpy as np
import pandas as pd
import os
from typing import Dict, Tuple

MODEL_PATH = "../models/gender_nutrition_model.pkl"
model = None
scaler = None
features = None

# Try to load model if it exists
try:
    if os.path.exists(MODEL_PATH):
        print("Loading model...")
        model_bundle = joblib.load(MODEL_PATH)
        model = model_bundle["model"]
        scaler = model_bundle["scaler"]
        features = model_bundle["features"]
        print("✅ Model loaded successfully")
    else:
        print("ℹ️  No trained model found. Using baseline calculations.")
except Exception as e:
    print(f"⚠️  Error loading model: {e}. Using baseline calculations.")
    model = None
    scaler = None
    features = None

def calculate_protein_needs(row: Dict) -> float:
    """Calculate daily protein needs in grams based on weight and activity level."""
    # Convert BMI to weight (kg) using average height of 1.7m (can be adjusted)
    height_m = 1.7
    weight_kg = row['BMI'] * (height_m ** 2)
    
    # Base protein needs: 0.8g per kg for sedentary adults, up to 2.2g/kg for athletes
    # Adjust based on gender and hormone status
    protein_multiplier = 1.2  # Default for general population
    
    if row.get('assigned_sex') == 'male' or (isinstance(row.get('gender_identity'), str) and 'male' in row.get('gender_identity', '').lower()):
        protein_multiplier = 1.4  # Slightly higher for males
    
    if row.get('hormone_stage') == 2:  # Testosterone stage
        protein_multiplier = 1.6  # Higher for those on testosterone
    
    return max(weight_kg * protein_multiplier, 50)  # Minimum 50g protein

def calculate_calcium_needs(row: Dict) -> float:
    """Calculate daily calcium needs in mg based on age and gender."""
    age = row['age']
    
    # Standard calcium recommendations in mg/day
    if age <= 18:
        return 1300
    elif age <= 50:
        if row.get('assigned_sex') == 'female' or (isinstance(row.get('gender_identity'), str) and 'female' in row.get('gender_identity', '').lower()):
            return 1000
        return 1000  # 1000mg for adult males
    else:  # 51+ years
        if row.get('assigned_sex') == 'female' or (isinstance(row.get('gender_identity'), str) and 'female' in row.get('gender_identity', '').lower()):
            return 1200  # Higher for post-menopausal women
        return 1000

def predict_nutrition(user_input):
    """Predict nutrition needs based on user input."""
    # First, calculate baseline values using standard formulas
    baseline_protein = calculate_protein_needs(user_input)
    baseline_calcium = calculate_calcium_needs(user_input)
    
    # If we have a trained model, use it to adjust the baseline
    if model is not None:
        # Convert to DataFrame for scaling
        input_df = pd.DataFrame([user_input])
        
        # Ensure all required features are present
        for feature in features:
            if feature not in input_df.columns:
                input_df[feature] = 0  # Default value if not provided
        
        # Reorder columns to match training data
        input_df = input_df[features]
        
        # Encode categorical variables if needed
        for col in ["gender_identity", "assigned_sex"]:
            if col in input_df.columns and input_df[col].dtype == 'object':
                le = LabelEncoder()
                input_df[col] = le.fit_transform(input_df[col].astype(str))
        
        # Scale input
        try:
            input_scaled = scaler.transform(input_df)
            # Make prediction
            pred = model.predict(input_scaled)
            
            # Blend baseline with model prediction (50-50 weight)
            protein = (baseline_protein + pred[0][0]) / 2
            calcium = (baseline_calcium + pred[0][1]) / 2
            
            return {
                "target_protein_g": round(float(protein), 2),
                "target_calcium_mg": round(float(calcium), 2),
                "source": "model_prediction"
            }
        except Exception as e:
            print(f"Warning: Using baseline calculation due to model error: {e}")
    
    # If model prediction fails, return baseline values
    return {
        "target_protein_g": round(baseline_protein, 2),
        "target_calcium_mg": round(baseline_calcium, 2),
        "source": "baseline_calculation"
    }

if __name__ == "__main__":
    # Example user input
    user_input = {
        "age": 28,
        "BMI": 22.5,
        "lean_mass_pct": 78.0,
        "bmr_kcal": 1550,
        "tdee_kcal": 2200,
        "hormone_stage": 0,       # 0=None, 1=Early, 2=Testosterone, 3=Long-term
        "assigned_sex": 1,        # Encoded value (0=Female, 1=Male, etc.)
        "gender_identity": 2      # Encoded value
    }
    
    # Get prediction
    result = predict_nutrition(user_input)
    
    if result:
        print("\n📊 Predicted Nutrition Targets:")
        print(f"Protein: {result['target_protein_g']} g/day")
        print(f"Calcium: {result['target_calcium_mg']} mg/day")
