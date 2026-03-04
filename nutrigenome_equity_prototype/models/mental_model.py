import os
import pandas as pd
import numpy as np
from joblib import load
from sklearn.preprocessing import MinMaxScaler

class MentalHealthModel:
    def __init__(self):
        self._is_initialized = False
        try:
            model_path = os.path.join(os.path.dirname(__file__), '..', 'models_saved', 'mental_health_model.pkl')
            self.model = load(model_path)
            # dummy scaler to normalize new inputs (keep consistent with training)
            self.scaler = MinMaxScaler(feature_range=(0,1))
            self.scaler.fit([[0,0,0],[12,10,5]])  # approximate min/max normalization
            self._is_initialized = True
        except Exception as e:
            print(f"Error loading mental health model: {e}")
            self._is_initialized = False
            
    def is_initialized(self) -> bool:
        """Check if the model is properly initialized."""
        return hasattr(self, '_is_initialized') and self._is_initialized
        
    def predict_score(self, sleep_hours, exercise_level, diet_type):
        X = np.array([[sleep_hours, exercise_level, diet_type]])
        Xs = self.scaler.transform(X)
        pred = float(self.model.predict(Xs)[0])
        # Rescale back to WHO-5 range (0–25)
        wellbeing_score = pred * 25
        return wellbeing_score

if __name__ == "__main__":
    mh = MentalHealthModel()
    print(mh.predict_score(7, 5, 2))
