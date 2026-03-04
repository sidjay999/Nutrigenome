import os
import re
import joblib
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def scaling(dataframe: pd.DataFrame) -> Tuple[np.ndarray, StandardScaler]:
    """Fit a StandardScaler on nutrition columns and return transformed data and scaler."""
    # Select only numeric columns that we want to scale
    numeric_cols = [
        'Calories', 'FatContent', 'SaturatedFatContent', 'CholesterolContent',
        'SodiumContent', 'CarbohydrateContent', 'FiberContent', 'SugarContent',
        'ProteinContent'
    ]
    
    # Ensure we only use columns that exist in the dataframe
    valid_cols = [col for col in numeric_cols if col in dataframe.columns]
    if not valid_cols:
        raise ValueError("No valid numeric columns found for scaling")
        
    # Select and scale only the valid numeric columns
    scaler = StandardScaler()
    prep_data = scaler.fit_transform(dataframe[valid_cols].astype(float).to_numpy())
    return prep_data, scaler


def nn_predictor(prep_data: np.ndarray) -> NearestNeighbors:
    """Build and fit a cosine-similarity brute-force NearestNeighbors index."""
    neigh = NearestNeighbors(metric="cosine", algorithm="brute")
    neigh.fit(prep_data)
    return neigh


def build_pipeline(
    neigh: NearestNeighbors, scaler: StandardScaler, params: Dict[str, Any]
) -> Pipeline:
    """Create an sklearn Pipeline that scales input then queries kNN."""
    transformer = FunctionTransformer(neigh.kneighbors, kw_args=params)
    pipeline = Pipeline([("std_scaler", scaler), ("NN", transformer)])
    return pipeline


def extract_ingredient_filtered_data(
    dataframe: pd.DataFrame, ingredients: List[str]
) -> pd.DataFrame:
    """Filter rows requiring all provided ingredients (case-insensitive)."""
    extracted_data = dataframe.copy()
    if ingredients:
        regex_string = "".join(map(lambda x: f"(?=.*{re.escape(x)})", ingredients))
        extracted_data = extracted_data[
            extracted_data["RecipeIngredientParts"].str.contains(
                regex_string, regex=True, flags=re.IGNORECASE
            )
        ]
    return extracted_data


def extract_quoted_strings(s: str) -> List[str]:
    """Find all the strings inside double quotes and return them as list."""
    return re.findall(r'"([^"]*)"', s)


class FoodRecommender:
    def __init__(self, dataset_path: str = None):
        """Initialize the food recommendation model."""
        self.dataset_path = dataset_path or os.path.join(
            os.path.dirname(__file__), '..', 'data', 'food_dataset.csv.gz'
        )
        self.model_path = os.path.join(
            os.path.dirname(__file__), '..', 'models_saved', 'food_recommender.pkl'
        )
        self.data = None
        self.prep_data = None
        self.scaler = None
        self.neigh = None
        self._is_initialized = False
        
        # Try to load existing model first
        if not self.load_model():
            # If loading fails, initialize new model
            self.initialize_model()
        
    def _load_data(self) -> pd.DataFrame:
        """Load and prepare the food dataset."""
        try:
            # Try to load from file first
            if os.path.exists(self.dataset_path):
                compression = 'gzip' if self.dataset_path.endswith('.gz') else None
                df = pd.read_csv(self.dataset_path, compression=compression)
                # Ensure numeric columns are properly typed
                numeric_cols = [
                    'Calories', 'FatContent', 'SaturatedFatContent', 'CholesterolContent',
                    'SodiumContent', 'CarbohydrateContent', 'FiberContent', 'SugarContent',
                    'ProteinContent'
                ]
                for col in numeric_cols:
                    if col in df.columns:
                        df[col] = pd.to_numeric(df[col], errors='coerce')
                return df
        except Exception as e:
            print(f"Warning: Could not load food dataset: {e}")
        
        # Fallback to sample data if file not found or error loading
        return self._generate_sample_data()
    
    def is_initialized(self) -> bool:
        """Check if the model is properly initialized."""
        return hasattr(self, '_is_initialized') and self._is_initialized
        
    def initialize_model(self) -> bool:
        """Initialize the model from scratch."""
        try:
            self.data = self._load_data()
            self.prep_data, self.scaler = scaling(self.data)
            self.neigh = nn_predictor(self.prep_data)
            self._is_initialized = True
            # Save the initialized model
            self.save_model()
            return True
        except Exception as e:
            print(f"Error initializing food model: {str(e)}")
            self._is_initialized = False
            return False
            
    def save_model(self) -> bool:
        """Save the model to disk."""
        try:
            os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
            model_data = {
                'data': self.data,
                'prep_data': self.prep_data,
                'scaler': self.scaler,
                'neigh': self.neigh
            }
            joblib.dump(model_data, self.model_path)
            return True
        except Exception as e:
            print(f"Error saving food model: {str(e)}")
            return False
            
    def load_model(self) -> bool:
        """Load the model from disk."""
        try:
            if not os.path.exists(self.model_path):
                return False
                
            model_data = joblib.load(self.model_path)
            self.data = model_data['data']
            self.prep_data = model_data['prep_data']
            self.scaler = model_data['scaler']
            self.neigh = model_data['neigh']
            self._is_initialized = True
            return True
        except Exception as e:
            print(f"Error loading food model: {str(e)}")
            return False
        
    def _generate_sample_data(self) -> pd.DataFrame:
        """Generate sample food data for demonstration."""
        self._is_initialized = True
        data = {
            'Name': [
                'Grilled Chicken', 'Salmon Fillet', 'Brown Rice', 'Quinoa', 
                'Broccoli', 'Spinach', 'Almonds', 'Greek Yogurt',
                'Sweet Potato', 'Avocado', 'Eggs', 'Oatmeal'
            ],
            'Calories': [165, 208, 112, 120, 55, 23, 579, 59, 86, 160, 143, 68],
            'FatContent': [3.6, 13, 0.9, 1.9, 0.6, 0.4, 49, 0.4, 0.1, 15, 10, 1.4],
            'SaturatedFatContent': [1.0, 2.5, 0.2, 0.2, 0.1, 0.1, 3.7, 0.1, 0.0, 2.1, 3.1, 0.2],
            'CholesterolContent': [85, 55, 0, 0, 0, 0, 0, 5, 0, 0, 372, 0],
            'SodiumContent': [74, 59, 5, 7, 33, 79, 1, 36, 55, 7, 142, 49],
            'CarbohydrateContent': [0, 0, 23.5, 21.3, 11.2, 3.6, 22, 3.6, 20, 8.5, 0.7, 12],
            'FiberContent': [0, 0, 1.8, 2.8, 2.6, 2.2, 12.5, 0.0, 3.0, 6.7, 0.0, 1.7],
            'SugarContent': [0, 0, 0.4, 0.9, 2.2, 0.4, 3.9, 3.2, 4.2, 0.7, 0.4, 0.5],
            'ProteinContent': [31, 20, 2.6, 4.4, 3.7, 2.9, 21, 10, 1.6, 2, 13, 2.4],
            'RecipeIngredientParts': [
                '"chicken" "olive oil" "salt" "pepper"',
                '"salmon" "olive oil" "lemon" "dill"',
                '"brown rice" "water" "salt"',
                '"quinoa" "water" "salt"',
                '"broccoli" "olive oil" "garlic" "salt"',
                '"spinach" "olive oil" "garlic"',
                '"almonds"',
                '"greek yogurt" "honey"',
                '"sweet potato" "olive oil" "salt"',
                '"avocado" "lime" "salt"',
                '"eggs" "butter" "salt" "pepper"',
                '"oats" "milk" "honey" "cinnamon"'
            ],
            'RecipeInstructions': [
                'Preheat grill. Season chicken. Grill until cooked through.',
                'Season salmon. Pan sear skin-side down first. Serve with lemon.',
                'Rinse rice. Add water and salt. Simmer until water is absorbed.',
                'Rinse quinoa. Add water and salt. Simmer until water is absorbed.',
                'Toss with oil and seasonings. Roast at 400°F until tender.',
                'Sauté with garlic and oil until wilted.',
                'Enjoy a handful as a snack.',
                'Top with honey and enjoy.',
                'Roast with oil and salt until caramelized.',
                'Mash with lime and salt. Serve on toast.',
                'Scramble in butter. Season with salt and pepper.',
                'Cook oats in milk. Top with honey and cinnamon.'
            ]
        }
        return pd.DataFrame(data)
    
    def recommend(
        self,
        nutrition_values: List[float],
        ingredients: Optional[List[str]] = None,
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Get food recommendations based on nutritional values and optional ingredients.
        
        Args:
            nutrition_values: List of 9 nutritional values in order:
                [Calories, Fat, SaturatedFat, Cholesterol, Sodium, Carbs, Fiber, Sugar, Protein]
            ingredients: Optional list of ingredients to filter by (all must be present)
            top_k: Number of recommendations to return
            
        Returns:
            List of recommended recipes with details
        """
        if len(nutrition_values) != 9:
            raise ValueError("Nutrition values must contain exactly 9 numbers")
        
        # Filter by ingredients if provided
        filtered_data = extract_ingredient_filtered_data(
            self.data, 
            [i.lower() for i in ingredients] if ingredients else []
        )
        
        if len(filtered_data) < top_k:
            # If not enough matches, fall back to unfiltered data
            filtered_data = self.data
        
        # Prepare parameters for kNN
        params = {
            'n_neighbors': min(top_k, len(filtered_data)),
            'return_distance': False
        }
        
        # Build and run the pipeline
        pipeline = build_pipeline(self.neigh, self.scaler, params)
        
        # Get indices of nearest neighbors
        indices = pipeline.transform([nutrition_values])[0]
        
        # Get the recommended recipes
        recommendations = filtered_data.iloc[indices].copy()
        
        # Format the output
        result = []
        for _, row in recommendations.iterrows():
            recipe = {
                'name': row['Name'],
                'calories': row['Calories'],
                'protein': row['ProteinContent'],
                'carbs': row['CarbohydrateContent'],
                'fat': row['FatContent'],
                'ingredients': extract_quoted_strings(row['RecipeIngredientParts']),
                'instructions': row['RecipeInstructions']
            }
            result.append(recipe)
        
        return result
        
        if len(filtered_data) == 0:
            return []
        
        # Get nearest neighbors
        distances, indices = self.knn.kneighbors(
            self.scaler.transform([nutrition_values]),
            n_neighbors=min(top_k, len(filtered_data))
        )
        
        # Prepare results
        results = []
        for idx in indices[0]:
            recipe = filtered_data.iloc[idx].to_dict()
            
            # Parse ingredients and instructions
            recipe['RecipeIngredientParts'] = self._extract_quoted_strings(
                recipe.get('RecipeIngredientParts', '')
            )
            recipe['RecipeInstructions'] = self._extract_quoted_strings(
                recipe.get('RecipeInstructions', '')
            )
            
            # Add nutrition info
            recipe['nutrition'] = {
                col: recipe.get(col) 
                for col in self.nutrition_columns
            }
            
            results.append(recipe)
        
        return results
    
    def get_nutrition_columns(self) -> List[str]:
        """Get the list of nutrition column names in order."""
        return self.nutrition_columns.copy()
