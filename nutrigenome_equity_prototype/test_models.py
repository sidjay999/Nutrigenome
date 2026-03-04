import unittest
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent))

# Import models
from models.genetic_model import GeneticFeaturesModel
from models.regional_diet_model import RegionalDietModel
from models.food_recommendation_model import FoodRecommender
from models.mental_health_model import MentalHealthModel
from models.gender_inclusive_model import GenderInclusiveModel

class TestModels(unittest.TestCase):
    """Test suite for all nutrition recommendation models."""
    
    def test_genetic_model_initialization(self):
        """Test GeneticFeaturesModel initialization."""
        try:
            model = GeneticFeaturesModel()
            self.assertIsNotNone(model)
            print("✅ GeneticFeaturesModel initialized successfully")
        except Exception as e:
            self.fail(f"Failed to initialize GeneticFeaturesModel: {str(e)}")
    
    def test_regional_diet_model_initialization(self):
        """Test RegionalDietModel initialization."""
        try:
            model = RegionalDietModel()
            self.assertIsNotNone(model)
            print("✅ RegionalDietModel initialized successfully")
        except Exception as e:
            self.fail(f"Failed to initialize RegionalDietModel: {str(e)}")
    
    def test_food_recommender_initialization(self):
        """Test FoodRecommender initialization."""
        try:
            model = FoodRecommender()
            self.assertIsNotNone(model)
            print("✅ FoodRecommender initialized successfully")
        except Exception as e:
            self.fail(f"Failed to initialize FoodRecommender: {str(e)}")
    
    def test_mental_health_model_initialization(self):
        """Test MentalHealthModel initialization."""
        try:
            model = MentalHealthModel()
            self.assertIsNotNone(model)
            print("✅ MentalHealthModel initialized successfully")
        except Exception as e:
            self.fail(f"Failed to initialize MentalHealthModel: {str(e)}")
    
    def test_gender_inclusive_model_initialization(self):
        """Test GenderInclusiveModel initialization."""
        try:
            model = GenderInclusiveModel()
            self.assertIsNotNone(model)
            print("✅ GenderInclusiveModel initialized successfully")
        except Exception as e:
            self.fail(f"Failed to initialize GenderInclusiveModel: {str(e)}")
    
    def test_genetic_model_prediction(self):
        """Test GeneticFeaturesModel prediction."""
        model = GeneticFeaturesModel()
        test_data = {
            'rs123': 'AT',
            'rs456': 'CT'
        }
        try:
            result = model.predict(test_data)
            self.assertIn('risk_level', result)
            self.assertIn('interpretation', result)
            print("✅ GeneticFeaturesModel prediction successful")
        except Exception as e:
            self.fail(f"GeneticFeaturesModel prediction failed: {str(e)}")
    
    def test_regional_model_recommendations(self):
        """Test RegionalDietModel recommendations."""
        model = RegionalDietModel()
        location = {
            'country': 'United States',
            'city': 'New York',
            'region_type': 'Urban'
        }
        try:
            recommendations = model.get_recommendations(location, ['Mediterranean', 'Asian'])
            self.assertIsInstance(recommendations, list)
            print("✅ RegionalDietModel recommendations successful")
        except Exception as e:
            self.fail(f"RegionalDietModel recommendations failed: {str(e)}")

if __name__ == "__main__":
    unittest.main()
