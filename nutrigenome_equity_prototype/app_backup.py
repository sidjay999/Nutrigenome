import os
import sys
import streamlit as st
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional

# Add the project root to the path
sys.path.append(str(Path(__file__).parent))

# Import models
from models.genetic_model import GeneticFeaturesModel
from models.food_model import FoodRecommender
from models.regional_model import RegionalDietModel
from models.mental_model import MentalHealthModel
from models.gender_model import GenderBasedNutritionModel

# Initialize session state
if 'models' not in st.session_state:
    st.session_state.models = None
if 'predictions' not in st.session_state:
    st.session_state.predictions = {}
if 'show_results' not in st.session_state:
    st.session_state.show_results = False

# Set page config
st.set_page_config(
    page_title="NutriGenome - Personalized Diet Recommendations",
    page_icon="🍏",
    layout="wide"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {font-size:24px; font-weight:bold; color:#2e86c1; margin-bottom:20px;}
    .section-header {font-size:20px; font-weight:bold; color:#2874a6; margin-top:20px; margin-bottom:10px;}
    .card {padding:15px; border-radius:10px; box-shadow:0 4px 6px rgba(0,0,0,0.1); margin-bottom:20px;}
    .nutrient-card {background-color:#e8f4f8; padding:15px; border-radius:8px; margin:10px 0;}
    .alert {background-color:#f8d7da; color:#721c24; padding:10px; border-radius:5px; margin:5px 0;}
    .success {background-color:#d4edda; color:#155724; padding:10px; border-radius:5px; margin:5px 0;}
    .recipe-card {border-left: 4px solid #3498db; padding-left: 15px; margin: 10px 0;}
</style>
""", unsafe_allow_html=True)

def init_models():
    """Initialize all models and return them in a dictionary."""
    try:
        st.write("Initializing models...")
        models = {}
        
        # Initialize each model one by one to catch which one fails
        try:
            st.write("Loading Genetic Features Model...")
            models['genetic'] = GeneticFeaturesModel()
            st.write("✓ Genetic Features Model loaded")
            
            st.write("Loading Food Recommender...")
            models['food'] = FoodRecommender()
            st.write("✓ Food Recommender loaded")
            
            st.write("Loading Regional Diet Model...")
            models['region'] = RegionalDietModel()
            st.write("✓ Regional Diet Model loaded")
            
            st.write("Loading Mental Health Model...")
            models['mental'] = MentalHealthModel()
            st.write("✓ Mental Health Model loaded")
            
            st.write("Loading Gender-Based Nutrition Model...")
            models['gender'] = GenderBasedNutritionModel()
            st.write("✓ Gender-Based Nutrition Model loaded")
            
            st.success("All models loaded successfully!")
            st.session_state.models_loaded = True
            return models
            
        except Exception as e:
            st.error(f"❌ Error initializing model: {str(e)}", icon="🚨")
            import traceback
            st.text(traceback.format_exc())
            st.session_state.models_loaded = False
            return None
            
    except Exception as e:
        st.error(f"Unexpected error during model initialization: {str(e)}", icon="🚨")
        st.session_state.models_loaded = False
        return None

def validate_models(models: Dict[str, Any]) -> bool:
    """Validate that all required models are loaded and functional."""
    if not models:
        return False
    required_models = ['genetic', 'food', 'region', 'mental', 'gender']
    missing = [name for name in required_models if name not in models]
    if missing:
        st.error(f"Missing required models: {', '.join(missing)}")
        return False
    return True

def safe_predict(model, method: str, *args, **kwargs):
    """Safely call a model's predict or recommend method."""
    try:
        if hasattr(model, method):
            return getattr(model, method)(*args, **kwargs)
        return None
    except Exception as e:
        st.error(f"Prediction error in {model.__class__.__name__}: {str(e)}")
        return None

def validate_inputs(form_data: Dict[str, Any]) -> List[str]:
    """Validate form inputs before processing."""
    errors = []
    
    # Age validation
    if 'age' in form_data and not (0 <= form_data['age'] <= 120):
        errors.append("Age must be between 0 and 120")
    
    # Weight validation
    if 'weight' in form_data and not (10 <= form_data['weight'] <= 300):
        errors.append("Weight must be between 10kg and 300kg")
    
    # Add more validations as needed
    
    return errors

def show_genetic_tab():
    st.header("🧬 Genetic Information")
    st.write("Enter your genetic markers for personalized recommendations.")
    
    col1, col2 = st.columns(2)
    with col1:
        st.selectbox("FTO Gene (rs9939609)", [0, 1, 2], key='snp_fto',
                    help="0=AA (lower risk), 1=AT (moderate risk), 2=TT (higher risk)")
    with col2:
        st.selectbox("MTHFR Gene (rs1801133)", [0, 1, 2], key='snp_mthfr',
                    help="0=CC (normal), 1=CT (mutation), 2=TT (homozygous mutation)")
    
    return {
        'snp_fto': st.session_state.snp_fto,
        'snp_mthfr': st.session_state.snp_mthfr
    }

def show_nutrition_tab():
    st.header("Nutritional Preferences")
    st.write("Enter your daily nutritional targets.")
    
    calories = st.slider("Daily Calories", 1000, 4000, 2000, 100)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        protein = st.number_input("Protein (g)", 0, 300, 100)
    with col2:
        carbs = st.number_input("Carbs (g)", 0, 500, 250)
    with col3:
        fat = st.number_input("Fat (g)", 0, 200, 70)
    
    ingredients = st.text_input("Preferred ingredients (comma separated)", 
                              "chicken, rice, vegetables")
    
    return {
        'nutrition': {
            'calories': calories,
            'protein': protein,
            'carbs': carbs,
            'fat': fat,
            'ingredients': [i.strip() for i in ingredients.split(',')]
        }
    }

def show_regional_tab():
    st.header("Regional & Lifestyle")
    
    col1, col2 = st.columns(2)
    with col1:
        region = st.selectbox("Region", 
                            ["Karnataka", "Maharashtra", "Tamil Nadu", "Kerala", "Punjab"])
        age = st.number_input("Age", 1, 120, 30)
        sex = st.radio("Sex", ["male", "female", "other"])
    with col2:
        energy = st.number_input("Daily Energy Intake (kcal)", 500, 5000, 2000)
        iron = st.number_input("Daily Iron (mg)", 0, 100, 15)
        vitc = st.number_input("Daily Vitamin C (mg)", 0, 1000, 90)
    
    return {
        'region': {
            'region': region,
            'age': age,
            'sex': sex,
            'energy': energy,
            'iron': iron,
            'vitc': vitc
        }
    }

def show_mental_health_tab():
    st.header("Mental Health & Lifestyle")
    
    sleep_hours = st.slider("Average Sleep (hours)", 0, 12, 7)
    exercise = st.slider("Exercise Level (1-10)", 1, 10, 5)
    diet_quality = st.slider("Diet Quality (1-5)", 1, 5, 3)
    
    return {
        'mental': {
            'sleep_hours': sleep_hours,
            'exercise_level': exercise,
            'diet_quality': diet_quality
        }
    }

def show_gender_tab():
    st.header("Gender & Body Composition")
    
    col1, col2 = st.columns(2)
    with col1:
        assigned_sex = st.radio("Assigned Sex at Birth", ["male", "female", "other"])
        gender_identity = st.radio("Gender Identity", ["male", "female", "non-binary"])
    with col2:
        age = st.number_input("Age", 1, 120, 30, key="gender_age")
        bmi = st.number_input("BMI", 10.0, 50.0, 22.5, 0.1)
        height_m = st.number_input("Height (m)", 1.0, 2.5, 1.7, 0.01)
    
    hormone_stage = st.selectbox(
        "Hormone Status",
        ["Not on hormone therapy", "Estrogen therapy", "Testosterone therapy"],
        index=0
    )
    
    hormone_mapping = {
        "Not on hormone therapy": 0,
        "Estrogen therapy": 1,
        "Testosterone therapy": 2
    }
    
    return {
        'gender': {
            'age': age,
            'BMI': bmi,
            'assigned_sex': assigned_sex,
            'gender_identity': gender_identity,
            'hormone_stage': hormone_mapping[hormone_stage],
            'height_m': height_m
        }
    }

def display_results(recommendations):
    st.markdown("## 🍽️ Your Personalized Diet Plan")
    
    # Summary Card
    st.markdown("### 📋 Summary")
    st.markdown(f"<div class='card'>{recommendations['summary']}</div>", 
               unsafe_allow_html=True)
    
    # Nutrients Section
    st.markdown("### 📊 Daily Nutrient Targets")
    nutrients_df = pd.DataFrame(
        list(recommendations['daily_nutrients'].items()),
        columns=['Nutrient', 'Amount']
    )
    st.dataframe(nutrients_df, hide_index=True, use_container_width=True)
    
    # Food Recommendations
    st.markdown("### 🥗 Recommended Foods")
    if recommendations['food_recommendations']:
        st.write("Here are some foods that match your profile:")
        cols = st.columns(3)
        for i, food in enumerate(recommendations['food_recommendations'][:6]):
            with cols[i % 3]:
                st.markdown(f"<div class='nutrient-card'>{food.title()}</div>", 
                           unsafe_allow_html=True)
    
    # Alerts
    if recommendations['alerts']:
        st.markdown("### ⚠️ Important Notes")
        for alert in recommendations['alerts']:
            st.markdown(f"<div class='alert'>{alert}</div>", 
                       unsafe_allow_html=True)
    
    # Wellbeing Score
    if 'wellbeing_score' in recommendations and recommendations['wellbeing_score'] is not None:
        st.markdown("### 😊 Wellbeing Assessment")
        wellbeing = recommendations['wellbeing_score']
        st.metric("Wellbeing Score", f"{wellbeing:.0f}/100", 
                 "Good" if wellbeing > 50 else "Needs Improvement")

def handle_form_submission():
    """Handle form submission and process all model predictions."""
    try:
        # Initialize models if not already loaded
        if not st.session_state.get('models'):
            st.session_state.models = init_models()
        
        if not validate_models(st.session_state.models):
            st.error("Please check the model initialization errors above.")
            return
        
        # Collect all form data
        form_data = {
            'genetic': {
                'snp_fto': st.session_state.get('snp_fto', 0),
                'snp_mthfr': st.session_state.get('snp_mthfr', 0)
            },
            'nutrition': {
                'calories': st.session_state.get('calories', 2000),
                'protein': st.session_state.get('protein', 100),
                'carbs': st.session_state.get('carbs', 250),
                'fat': st.session_state.get('fat', 70),
                'ingredients': [i.strip() for i in st.session_state.get('ingredients', '').split(',') if i.strip()]
            },
            # Add other form fields from other tabs
        }
        
        # Validate inputs
        errors = validate_inputs(form_data)
        if errors:
            for error in errors:
                st.error(error)
            return
        
        # Get predictions from all models
        predictions = {}
        for model_name, model in st.session_state.models.items():
            if model_name in form_data:
                try:
                    if hasattr(model, 'predict'):
                        predictions[model_name] = safe_predict(model, 'predict', **form_data[model_name])
                    elif hasattr(model, 'recommend'):
                        predictions[model_name] = safe_predict(model, 'recommend', **form_data[model_name])
                except Exception as e:
                    st.error(f"Error in {model_name} model: {str(e)}")
        
        # Store predictions in session state
        st.session_state.predictions = predictions
        st.session_state.show_results = True
        
    except Exception as e:
        st.error(f"Error processing form: {str(e)}")

def display_predictions():
    """Display the model predictions in a user-friendly format."""
    if not st.session_state.get('show_results') or 'predictions' not in st.session_state:
        return
    
    st.markdown("## 🍽️ Your Personalized Diet Plan")
    
    # Display food recommendations
    if 'food' in st.session_state.predictions and st.session_state.predictions['food']:
        with st.expander("### 🥗 Recommended Foods", expanded=True):
            for food in st.session_state.predictions['food'][:5]:  # Show top 5
                with st.container():
                    st.markdown(f"#### 🍽️ {food.get('name', 'Unnamed Recipe')}")
                    
                    # Nutrition info in columns
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Calories", f"{food.get('calories', 0):.0f}")
                    with col2:
                        st.metric("Protein", f"{food.get('protein', 0):.1f}g")
                    with col3:
                        st.metric("Carbs", f"{food.get('carbs', 0):.1f}g")
                    
                    # Ingredients and Instructions
                    with st.expander("View Ingredients & Instructions"):
                        st.write("**Ingredients:**")
                        for ing in food.get('ingredients', []):
                            st.write(f"- {ing}")
                        
                        if 'instructions' in food and food['instructions']:
                            st.write("**Instructions:**")
                            st.write(food['instructions'])
                    
                    st.markdown("---")
    
    # Display genetic insights if available
    if 'genetic' in st.session_state.predictions and st.session_state.predictions['genetic']:
        with st.expander("### 🧬 Genetic Insights", expanded=True):
            genetic = st.session_state.predictions['genetic']
            if 'risk_level' in genetic:
                st.markdown(f"**Genetic Risk Level:** {genetic['risk_level'].capitalize()}")
            if 'recommendation' in genetic:
                st.markdown(f"**Recommendation:** {genetic['recommendation']}")
    
    # Add other model results sections as needed...

def main():
    st.title("🍏 NutriGenome - Personalized Diet Recommendations")
    st.markdown("""
    Get personalized diet recommendations based on your unique profile, 
    including genetic markers, lifestyle, and nutritional needs.
    """)
    
    # Initialize models on first run
    if st.session_state.models is None:
        st.session_state.models = init_models()
        if not validate_models(st.session_state.models):
            st.error("Failed to initialize required models. Please check the logs.")
            return
    
    # Create tabs for different sections
    with st.form("diet_form"):
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "🧬 Genetics", "🍎 Nutrition", "🌍 Region", "😊 Lifestyle", "👤 Profile"
        ])
        
        with tab1:
            show_genetic_tab()
        
        with tab2:
            show_nutrition_tab()
        
        with tab3:
            show_regional_tab()
        
        with tab4:
            show_mental_health_tab()
        
        with tab5:
            show_gender_tab()
        
        # Generate Recommendations Button
        submitted = st.form_submit_button(
            "🚀 Generate My Diet Plan",
            type="primary",
            use_container_width=True,
            on_click=handle_form_submission
        )
    
    # Display loading state
    if submitted:
        with st.spinner("🧠 Analyzing your profile and generating recommendations..."):
            pass
    
    # Display results if available
    display_predictions()

if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.DEBUG)
    logger = logging.getLogger(__name__)
    
    try:
        logger.info("Starting NutriGenome application...")
        main()
    except Exception as e:
        logger.error(f"Application error: {str(e)}", exc_info=True)
        st.error(f"A critical error occurred: {str(e)}")
        st.stop()
