import pandas as pd
import joblib
import os

class RegionalDietModel:
    def __init__(self):
        # Load the trained model (.pkl)
        model_path = os.path.join(os.path.dirname(__file__), '..', 'models_saved', 'regional_diet_model.pkl')
        self.model = joblib.load(model_path)
        self._is_initialized = True

        # Feature names must match training time
        self.feature_columns = [
            'AGE_YEAR', 'ENERGY_kcal', 'IRON_mg', 'VITC_mg',
            'HEIGHT', 'WEIGHT',
            'SEX_1',                 # Encoded gender (example)
            'ADM1_NAME_Karnataka',   # Example region (add others when known)
            'AREA_TYPE_2'            # Urban/Rural if used
        ]

    def predict(self, region: str, age: int, sex: str, energy: float, iron: float, vitc: float, 
                height: float = 160, weight: float = 55, area_type: int = 1):
        """
        Predict protein, carbs, fat intake for given individual features.
        """
        # Prepare feature vector
        sample = pd.DataFrame({
            'AGE_YEAR': [age],
            'ENERGY_kcal': [energy],
            'IRON_mg': [iron],
            'VITC_mg': [vitc],
            'HEIGHT': [height],
            'WEIGHT': [weight],
            f'SEX_{sex}': [1],
            f'ADM1_NAME_{region}': [1],
            f'AREA_TYPE_{area_type}': [1],
        }).reindex(columns=self.feature_columns, fill_value=0)

        # Predict
        y_pred = self.model.predict(sample)
        return {
            "Protein_g": round(float(y_pred[0][0]), 2),
            "Carbohydrates_g": round(float(y_pred[0][1]), 2),
            "Fat_g": round(float(y_pred[0][2]), 2)
        }
        
    def is_initialized(self):
        """Check if the model is properly initialized."""
        return hasattr(self, '_is_initialized') and self._is_initialized


if __name__ == "__main__":
    # Test locally
    model = RegionalDietModel()
    output = model.predict(
        region="Karnataka",
        age=25,
        sex="1",
        energy=2100,
        iron=12,
        vitc=60
    )
    print("Predicted Nutrient Requirements:", output)
