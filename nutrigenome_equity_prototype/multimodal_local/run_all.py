import os
import sys
from pathlib import Path
import json

# Add parent directory to path to import models
sys.path.append(str(Path(__file__).parent.parent))

from models.genetic_model import GeneticFeaturesModel
from models.food_model import FoodRecommender
from models.regional_model import RegionalDietModel
from models.mental_model import MentalHealthModel
from models.gender_model import GenderBasedNutritionModel

def run_genetic_model(snp_data):
    """Run genetic model with SNP data."""
    model = GeneticFeaturesModel()
    # Convert SNP data to the expected format
    snp_dict = {f"SNP_{i+1}": val for i, val in enumerate(snp_data)}
    result = model.predict(snp_dict)
    return {
        'genetic_risk': result.get('risk_level', 'unknown'),
        'genetic_recommendations': result.get('recommendation', '')
    }

def run_food_model(nutrition_input):
    """Run food recommendation model."""
    model = FoodRecommender()
    recommendations = model.recommend(
        nutrition_values=[
            nutrition_input['calories'],
            nutrition_input['protein'],
            nutrition_input['carbs'],
            nutrition_input['fat'],
            0,  # sugar
            0,  # fiber
            0,  # sodium
            0,  # cholesterol
            0   # saturated_fat
        ],
        ingredients=nutrition_input.get('ingredients', []),
        top_k=5
    )
    return {
        'recommended_foods': [food['name'] for food in recommendations],
        'nutrition_breakdown': recommendations
    }

def run_regional_model(region_data):
    """Run regional diet model."""
    model = RegionalDietModel()
    prediction = model.predict(
        region=region_data['region'],
        age=region_data['age'],
        sex=region_data['sex'],
        energy=region_data['energy'],
        iron=region_data['iron'],
        vitc=region_data['vitc']
    )
    return {
        'regional_recommendations': prediction,
        'region': region_data['region']
    }

def run_mental_health_model(mental_data):
    """Run mental health model."""
    model = MentalHealthModel()
    score = model.predict_score(
        sleep_hours=mental_data['sleep_hours'],
        exercise_level=mental_data['exercise_level'],
        diet_type=mental_data['diet_quality']
    )
    return {
        'wellbeing_score': score,
        'recommendations': 'Consider increasing sleep and exercise' if score < 50 else 'Good balance maintained'
    }

def run_gender_model(gender_data):
    """Run gender-based nutrition model."""
    model = GenderBasedNutritionModel()
    result = model.predict(gender_data)
    return {
        'protein_needs': result.get('protein', {}).get('recommended', 0),
        'calcium_needs': result.get('calcium', {}).get('recommended', 0)
    }

def run_all_models(user_input):
    """Run all models and return combined results."""
    results = {}
    
    # Run each model with relevant input
    if 'genetic' in user_input:
        results['genetic'] = run_genetic_model(user_input['genetic'])
    
    if 'nutrition' in user_input:
        results['food'] = run_food_model(user_input['nutrition'])
    
    if 'region' in user_input:
        results['region'] = run_regional_model(user_input['region'])
    
    if 'mental' in user_input:
        results['mental'] = run_mental_health_model(user_input['mental'])
    
    if 'gender' in user_input:
        results['gender'] = run_gender_model(user_input['gender'])
    
    return results

if __name__ == "__main__":
    # Example usage
    example_input = {
        'genetic': [0, 1],  # SNP values
        'nutrition': {
            'calories': 2000,
            'protein': 100,
            'carbs': 250,
            'fat': 70,
            'ingredients': ['chicken', 'rice']
        },
        'region': {
            'region': 'Karnataka',
            'age': 30,
            'sex': 'male',
            'energy': 2000,
            'iron': 15,
            'vitc': 90
        },
        'mental': {
            'sleep_hours': 7,
            'exercise_level': 4,
            'diet_quality': 3
        },
        'gender': {
            'age': 30,
            'BMI': 22.5,
            'assigned_sex': 'male',
            'gender_identity': 'male',
            'hormone_stage': 0,
            'height_m': 1.75
        }
    }
    
    results = run_all_models(example_input)
    print(json.dumps(results, indent=2))
