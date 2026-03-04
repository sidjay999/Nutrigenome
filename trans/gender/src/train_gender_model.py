# %% [Cell 1] - Imports
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os
import time
from typing import Dict, Tuple, Optional
from pathlib import Path

# %% [Cell 2] - Configuration
# File paths
BASE_DIR = Path(__file__).parent.parent
DATA_PATH = str(BASE_DIR / "data" / "gender_sample.csv")
MODEL_PATH = str(BASE_DIR / "models" / "gender_nutrition_model.pkl")

# Model hyperparameters
MODEL_PARAMS = {
    'n_estimators': 200,
    'max_depth': 10,
    'random_state': 42,
    'n_jobs': -1
}

# Random seed for reproducibility
RANDOM_STATE = 42
TEST_SIZE = 0.2

# %% [Cell 3] - Utility Functions
def calculate_protein_needs(row: Dict) -> float:
    """
    Calculate daily protein needs in grams based on weight and activity level.
    
    Args:
        row: Dictionary containing user data (BMI, assigned_sex, gender_identity, hormone_stage)
        
    Returns:
        float: Recommended protein intake in grams
    """
    try:
        height_m = 1.7  # Average height in meters
        weight_kg = row['BMI'] * (height_m ** 2)
        
        protein_multiplier = 1.2  # Default for general population
        
        if row.get('assigned_sex') == 'male' or (isinstance(row.get('gender_identity'), str) and 
                                               'male' in row.get('gender_identity', '').lower()):
            protein_multiplier = 1.4
            
        if row.get('hormone_stage') == 2:  # Testosterone stage
            protein_multiplier = 1.6
            
        return max(weight_kg * protein_multiplier, 50)  # Minimum 50g protein
    except Exception as e:
        print(f"Error calculating protein needs: {e}")
        return 70.0  # Default fallback value

def calculate_calcium_needs(row: Dict) -> float:
    """
    Calculate daily calcium needs in mg based on age and gender.
    
    Args:
        row: Dictionary containing user data (age, assigned_sex, gender_identity)
        
    Returns:
        float: Recommended calcium intake in mg
    """
    try:
        age = row['age']
        
        if age <= 18:
            return 1300
        elif age <= 50:
            if (row.get('assigned_sex') == 'female' or 
                (isinstance(row.get('gender_identity'), str) and 
                 'female' in row.get('gender_identity', '').lower())):
                return 1000
            return 1000
        else:  # 51+ years
            if (row.get('assigned_sex') == 'female' or 
                (isinstance(row.get('gender_identity'), str) and 
                 'female' in row.get('gender_identity', '').lower())):
                return 1200
            return 1000
    except Exception as e:
        print(f"Error calculating calcium needs: {e}")
        return 1000.0  # Default fallback value

# %% [Cell 4] - Data Loading and Preprocessing
def load_and_preprocess_data(data_path: str) -> pd.DataFrame:
    """Load and preprocess the dataset."""
    print("\n" + "="*50)
    print("🚀 Loading and Preprocessing Data")
    print("="*50)
    
    start_time = time.time()
    
    try:
        # Load data
        print(f"📂 Loading data from: {data_path}")
        df = pd.read_csv(data_path)
        print(f"✅ Loaded {len(df)} rows")
        
        # Calculate target values
        print("\n🔍 Calculating target values...")
        df['protein_g'] = df.apply(calculate_protein_needs, axis=1)
        df['calcium_mg'] = df.apply(calculate_calcium_needs, axis=1)
        
        # Select features
        features = [
            "age", "BMI", "lean_mass_pct", "bmr_kcal", "tdee_kcal",
            "hormone_stage", "assigned_sex", "gender_identity"
        ]
        
        # Encode categorical columns
        print("\n🔠 Encoding categorical variables...")
        label_encoders = {}
        for col in ["gender_identity", "assigned_sex"]:
            if col in df.columns and df[col].dtype == 'object':
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                label_encoders[col] = le
        
        # Fill missing values with column means
        print("🔄 Handling missing values...")
        for col in features:
            if df[col].dtype in ['int64', 'float64']:
                df[col] = df[col].fillna(df[col].mean())
        
        print(f"\n✨ Preprocessing completed in {time.time() - start_time:.2f} seconds")
        return df, features, label_encoders
        
    except Exception as e:
        print(f"❌ Error during data loading/preprocessing: {str(e)}")
        raise

# %% [Cell 5] - Data Splitting and Scaling
def prepare_training_data(df: pd.DataFrame, features: list, test_size: float = 0.2, 
                         random_state: int = 42) -> tuple:
    """
    Prepare data for training by splitting into train/test sets and scaling.
    
    Args:
        df: Preprocessed DataFrame
        features: List of feature column names
        test_size: Proportion of data to use for testing
        random_state: Random seed for reproducibility
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test, scaler)
    """
    print("\n" + "="*50)
    print("📊 Preparing Training Data")
    print("="*50)
    
    start_time = time.time()
    
    try:
        # Select features and targets
        X = df[features]
        y = df[["protein_g", "calcium_mg"]]
        
        # Split data
        print(f"\n🔄 Splitting data (test_size={test_size}, random_state={random_state})...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        # Scale features
        print("📏 Scaling features...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        print(f"\n📊 Training set: {X_train_scaled.shape[0]} samples")
        print(f"📊 Test set: {X_test_scaled.shape[0]} samples")
        print(f"✨ Data preparation completed in {time.time() - start_time:.2f} seconds")
        
        return X_train_scaled, X_test_scaled, y_train, y_test, scaler
        
    except Exception as e:
        print(f"❌ Error during data preparation: {str(e)}")
        raise

# %% [Cell 6] - Model Training and Evaluation
def train_model(X_train, y_train, params: Optional[dict] = None):
    """
    Train a Random Forest Regressor model.
    
    Args:
        X_train: Training features
        y_train: Training targets
        params: Dictionary of model parameters
        
    Returns:
        RandomForestRegressor: Trained model
    """
    print("\n" + "="*50)
    print("🤖 Training Model")
    print("="*50)
    
    start_time = time.time()
    
    try:
        if params is None:
            params = MODEL_PARAMS
            
        print("\n⚙️ Model Parameters:")
        for key, value in params.items():
            print(f"  - {key}: {value}")
            
        print("\n🔄 Training model...")
        model = RandomForestRegressor(**params)
        model.fit(X_train, y_train)
        
        print(f"\n✅ Model trained in {time.time() - start_time:.2f} seconds")
        return model
        
    except Exception as e:
        print(f"❌ Error during model training: {str(e)}")
        raise

def evaluate_model(model, X_test, y_test):
    """Evaluate the trained model on test data."""
    print("\n" + "="*50)
    print("📊 Model Evaluation")
    print("="*50)
    
    try:
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Print metrics
        print("\n📈 Performance Metrics:")
        print(f"  - Mean Absolute Error: {mae:.2f}")
        print(f"  - R² Score: {r2:.4f}")
        
        # Feature importance
        print("\n🔍 Feature Importance:")
        importances = model.feature_importances_
        feature_importance = pd.DataFrame({
            'Feature': features,
            'Importance': importances
        }).sort_values('Importance', ascending=False)
        
        print("\n" + feature_importance.to_string(index=False))
        
        return mae, r2
        
    except Exception as e:
        print(f"❌ Error during model evaluation: {str(e)}")
        raise

def save_model(model, scaler, features, model_path: str):
    """Save the trained model and related artifacts."""
    print("\n" + "="*50)
    print("💾 Saving Model")
    print("="*50)
    
    try:
        # Create models directory if it doesn't exist
        model_dir = os.path.dirname(model_path)
        os.makedirs(model_dir, exist_ok=True)
        
        # Save model and artifacts
        model_data = {
            'model': model,
            'scaler': scaler,
            'features': features,
            'timestamp': time.time(),
            'model_type': 'RandomForestRegressor',
            'model_version': '1.0.0'
        }
        
        joblib.dump(model_data, model_path)
        print(f"\n✅ Model saved to: {model_path}")
        
    except Exception as e:
        print(f"❌ Error saving model: {str(e)}")
        raise

# %% [Cell 7] - Main Execution Block
if __name__ == "__main__":
    try:
        # 1. Load and preprocess data
        df, features, label_encoders = load_and_preprocess_data(DATA_PATH)
        
        # 2. Prepare training data
        X_train, X_test, y_train, y_test, scaler = prepare_training_data(
            df, features, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        
        # 3. Train model
        model = train_model(X_train, y_train, MODEL_PARAMS)
        
        # 4. Evaluate model
        evaluate_model(model, X_test, y_test)
        
        # 5. Save model
        save_model(model, scaler, features, MODEL_PATH)
        
        print("\n" + "="*50)
        print("🎉 Training completed successfully!")
        print("="*50)
        
    except Exception as e:
        print("\n" + "="*50)
        print("❌ Training failed!")
        print("="*50)
        print(f"Error: {str(e)}")
        raise
