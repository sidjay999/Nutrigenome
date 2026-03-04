from typing import Dict, List, Any
import numpy as np

def combine_recommendations(model_outputs: Dict[str, Any]) -> Dict[str, Any]:
    """
    Combine outputs from all models into a unified recommendation.
    
    Args:
        model_outputs: Dictionary containing outputs from all models
        
    Returns:
        Dict containing combined recommendations
    """
    # Initialize default values
    combined = {
        'summary': 'Balanced diet recommended',
        'daily_protein': 60,  # Default value if not provided by models
        'daily_calories': 2000,  # Default value
        'avoid_foods': [],
        'recommended_foods': [],
        'alerts': [],
        'nutrient_breakdown': {},
        'model_specific': {}
    }
    
    # Process genetic model outputs
    if 'genetic' in model_outputs:
        genetic = model_outputs['genetic']
        combined['model_specific']['genetic'] = genetic
        
        if genetic.get('genetic_risk') == 'high':
            combined['alerts'].append('High genetic risk detected - consider consulting a dietitian')
            combined['avoid_foods'].extend(['processed_meats', 'high_sodium_foods'])
    
    # Process food recommendations
    if 'food' in model_outputs:
        food = model_outputs['food']
        combined['recommended_foods'] = food.get('recommended_foods', [])
        
        # Get nutrition from first recommended food if available
        if food.get('nutrition_breakdown'):
            combined['nutrient_breakdown'] = food['nutrition_breakdown'][0] if food['nutrition_breakdown'] else {}
    
    # Process regional recommendations
    if 'region' in model_outputs:
        region = model_outputs['region']
        combined['model_specific']['region'] = region
        
        # Add regional foods if available
        if 'regional_recommendations' in region:
            if isinstance(region['regional_recommendations'], dict):
                combined['recommended_foods'].extend(
                    region['regional_recommendations'].get('recommended_foods', [])
                )
    
    # Process mental health
    if 'mental' in model_outputs:
        mental = model_outputs['mental']
        combined['wellbeing_score'] = mental.get('wellbeing_score', 0)
        
        if mental.get('wellbeing_score', 0) < 50:
            combined['alerts'].append('Low wellbeing score - consider lifestyle changes')
    
    # Process gender-based recommendations
    if 'gender' in model_outputs:
        gender = model_outputs['gender']
        combined['daily_protein'] = gender.get('protein_needs', combined['daily_protein'])
        
        # Adjust calories based on protein needs (very simplified)
        combined['daily_calories'] = int(combined['daily_protein'] * 20)  # Rough estimate
    
    # Remove duplicates from recommended and avoid foods
    combined['recommended_foods'] = list(set(combined['recommended_foods']))
    combined['avoid_foods'] = list(set(combined['avoid_foods']))
    
    # Generate final summary
    combined['summary'] = generate_summary(combined)
    
    return combined

def generate_summary(recommendations: Dict[str, Any]) -> str:
    """Generate a human-readable summary of the recommendations."""
    parts = []
    
    # Add protein info
    parts.append(f"Aim for {recommendations['daily_protein']}g of protein daily.")
    
    # Add food recommendations
    if recommendations['recommended_foods']:
        food_list = ', '.join(recommendations['recommended_foods'][:5])
        parts.append(f"Include: {food_list} in your diet.")
    
    # Add alerts if any
    if recommendations['alerts']:
        parts.append("Note: " + ". ".join(recommendations['alerts']))
    
    return " ".join(parts)

def format_for_display(recommendations: Dict[str, Any]) -> Dict[str, Any]:
    """Format the recommendations for display in the Streamlit app."""
    return {
        'summary': recommendations.get('summary', 'No summary available'),
        'daily_nutrients': {
            'Protein (g)': recommendations.get('daily_protein', 0),
            'Calories': recommendations.get('daily_calories', 0),
            'Calcium (mg)': recommendations.get('daily_calcium', 0)
        },
        'food_recommendations': recommendations.get('recommended_foods', []),
        'foods_to_limit': recommendations.get('avoid_foods', []),
        'alerts': recommendations.get('alerts', []),
        'wellbeing_score': recommendations.get('wellbeing_score', None)
    }
