import streamlit as st
import os
import sys
from pathlib import Path
from typing import Dict, Any, List
import pandas as pd
import numpy as np
import logging

# Add project root to path
sys.path.append(str(Path(__file__).parent))

# Import models
from models.genetic_model import GeneticFeaturesModel
from models.regional_model import RegionalDietModel
from models.food_model import FoodRecommender
from models.mental_model import MentalHealthModel
from models.gender_model import GenderBasedNutritionModel

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize session state
if 'models' not in st.session_state:
    st.session_state.models = None
if 'predictions' not in st.session_state:
    st.session_state.predictions = {}
if 'form_data' not in st.session_state:
    st.session_state.form_data = {}
if 'show_results' not in st.session_state:
    st.session_state.show_results = False

def initialize_models():
    """Initialize all models with proper error handling."""
    models = {}
    
    # Initialize each model with progress and error handling
    with st.spinner("🧬 Loading models..."):
        # Genetic Model
        try:
            models['genetic'] = GeneticFeaturesModel()
            st.sidebar.success("✅ Genetic model loaded")
        except Exception as e:
            st.sidebar.error(f"❌ Genetic model failed to load: {str(e)}")
            models['genetic'] = None
        
        # Regional Model
        try:
            models['regional'] = RegionalDietModel()
            st.sidebar.success("✅ Regional model loaded")
        except Exception as e:
            st.sidebar.error(f"❌ Regional model failed to load: {str(e)}")
            models['regional'] = None
            
        # Food Recommender
        try:
            models['food'] = FoodRecommender()
            if models['food'].is_initialized():
                st.sidebar.success("✅ Food recommender loaded")
            else:
                st.sidebar.warning("⚠️ Food recommender loaded with limited functionality")
        except Exception as e:
            st.sidebar.error(f"❌ Food recommender failed to load: {str(e)}")
            models['food'] = None
            
        # Mental Health Model
        try:
            models['mental'] = MentalHealthModel()
            st.sidebar.success("✅ Mental health model loaded")
        except Exception as e:
            st.sidebar.error(f"❌ Mental health model failed to load: {str(e)}")
            models['mental'] = None
            
        # Gender Model
        try:
            models['gender'] = GenderBasedNutritionModel()
            st.sidebar.success("✅ Gender model loaded")
        except Exception as e:
            st.sidebar.error(f"❌ Gender model failed to load: {str(e)}")
            models['gender'] = None
    
    return models

def validate_models(models: Dict[str, Any]) -> bool:
    """Validate that all required models are loaded and functional."""
    if not models:
        st.error("No models were loaded. Please check the model files and try again.")
        return False
        
    # Define required models with friendly names
    model_names = {
        'genetic': 'Genetic Features Model',
        'food': 'Food Recommendation Model',
        'regional': 'Regional Diet Model',
        'mental': 'Mental Health Model',
        'gender': 'Gender Nutrition Model'
    }
    
    # Check each model
    missing = []
    for model_key, model_name in model_names.items():
        if models.get(model_key) is None:
            missing.append(model_name)
    
    # Show warnings but don't block the app
    if missing:
        st.warning(
            f"Some models couldn't be loaded: {', '.join(missing)}. "
            "The app will continue with limited functionality."
        )
    
    # Only require the food model to be present
    return models.get('food') is not None

def safe_predict(model, method: str, *args, **kwargs):
    """Safely call a model's predict or recommend method."""
    try:
        if hasattr(model, method):
            return getattr(model, method)(*args, **kwargs)
        return None
    except Exception as e:
        st.error(f"Prediction error in {model.__class__.__name__}: {str(e)}")
        return None

def validate_inputs(form_data: Dict[str, Any]) -> bool:
    """Validate form inputs before processing.
    
    Args:
        form_data: Dictionary containing form data from all steps
        
    Returns:
        bool: True if all required inputs are valid, False otherwise
    """
    if not form_data:
        st.error("No form data provided.")
        return False
    
    # Step 1: Genetic Information (if available)
    if 'genetic' in form_data:
        genetic = form_data['genetic']
        if not genetic.get('genetic_data'):
            st.warning("Genetic data not available - using lifestyle and food patterns only.")
    
    # Step 2: Regional Information
    if 'regional' in form_data:
        regional = form_data['regional']
        if not all([regional.get('country'), regional.get('region_type')]):
            st.error("Please fill in all required regional information.")
            return False
    
    # Step 3: Food Preferences
    if 'food' in form_data:
        food = form_data['food']
        if not food.get('preferred_cuisines'):
            st.error("Please select at least one preferred cuisine.")
            return False
    
    # Step 4: Lifestyle
    if 'lifestyle' in form_data:
        lifestyle = form_data['lifestyle']
        if not lifestyle.get('activity_level') or not lifestyle.get('stress_level'):
            st.error("Please fill in all lifestyle information.")
            return False
    
    # Step 5: Personal Profile
    if 'profile' in form_data:
        profile = form_data['profile']
        required_fields = ['name', 'age', 'gender', 'height', 'weight', 'health_goal']
        if not all(profile.get(field) for field in required_fields):
            st.error("Please fill in all required profile information.")
            return False
        
        # Additional validation for numeric fields
        if not (0 < profile.get('age', 0) <= 120):
            st.error("Please enter a valid age between 1 and 120.")
            return False
            
        if not (50 <= profile.get('height', 0) <= 250):
            st.error("Please enter a valid height between 50cm and 250cm.")
            return False
            
        if not (20 <= profile.get('weight', 0) <= 300):
            st.error("Please enter a valid weight between 20kg and 300kg.")
            return False
    
    return True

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
        for i, food in enumerate(recommendations['food_recommendations'][:6]):  # Show top 6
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
        with st.spinner("🔍 Analyzing your profile..."):
            # Initialize models if not already done
            if 'models' not in st.session_state:
                st.session_state.models = initialize_models()
            
            # Get form data from session state
            form_data = st.session_state.get('form_data', {})
            
            # Validate required fields
            if not form_data:
                st.error("Please fill out the form first.")
                return
                
            # Initialize predictions dictionary
            predictions = {}
            
            # Process genetic data if available
            if 'genetic' in form_data and st.session_state.models.get('genetic'):
                try:
                    predictions['genetic'] = safe_predict(
                        st.session_state.models['genetic'],
                        'predict',
                        form_data['genetic']
                    )
                except Exception as e:
                    st.warning(f"⚠️ Could not process genetic data: {str(e)}")
            
            # Process food preferences
            if st.session_state.models.get('food'):
                try:
                    # Map form data to food model input format
                    food_input = {
                        'nutrition_values': [
                            form_data.get('calories', 2000),
                            form_data.get('fat', 70),
                            form_data.get('saturated_fat', 20),
                            form_data.get('cholesterol', 300),
                            form_data.get('sodium', 2300),
                            form_data.get('carbs', 250),
                            form_data.get('fiber', 25),
                            form_data.get('sugar', 50),
                            form_data.get('protein', 100)
                        ],
                        'ingredients': form_data.get('ingredients', []),
                        'top_k': 5
                    }
                    predictions['food'] = safe_predict(
                        st.session_state.models['food'],
                        'recommend',
                        **food_input
                    )
                except Exception as e:
                    st.warning(f"⚠️ Could not generate food recommendations: {str(e)}")
            
            # Process regional data if available
            if 'regional' in form_data and st.session_state.models.get('regional'):
                try:
                    predictions['regional'] = safe_predict(
                        st.session_state.models['regional'],
                        'get_recommendations',
                        form_data['regional']
                    )
                except Exception as e:
                    st.warning(f"⚠️ Could not process regional data: {str(e)}")
            
            # Process mental health data if available
            if 'mental' in form_data and st.session_state.models.get('mental'):
                try:
                    predictions['mental'] = safe_predict(
                        st.session_state.models['mental'],
                        'get_mental_health_recommendations',
                        form_data['mental']
                    )
                except Exception as e:
                    st.warning(f"⚠️ Could not process mental health data: {str(e)}")
            
            # Process gender data if available
            if 'gender' in form_data and st.session_state.models.get('gender'):
                try:
                    predictions['gender'] = safe_predict(
                        st.session_state.models['gender'],
                        'get_gender_recommendations',
                        form_data['gender']
                    )
                except Exception as e:
                    st.warning(f"⚠️ Could not process gender data: {str(e)}")
            
            # Store predictions in session state
            st.session_state.predictions = predictions
            st.session_state.show_results = True
            
            # Show success message
            st.success("✅ Your personalized diet plan is ready!")
            st.balloons()
            
    except Exception as e:
        st.error(f"❌ An error occurred: {str(e)}")
        import traceback
        st.text(traceback.format_exc())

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

def show_genetic_tab():
    """Show genetic information input form."""
    st.header("🧬 Genetic Information")
    with st.container():
        st.markdown("### Upload your genetic data or enter SNP information")
        
        # Option 1: Upload file
        uploaded_file = st.file_uploader("Upload your genetic data file", type=['txt', 'csv'])
        
        # Option 2: Manual entry
        st.markdown("---")
        st.markdown("### Or enter SNP information manually")
        col1, col2 = st.columns(2)
        with col1:
            rs123 = st.selectbox("rs123 (FTO Gene)", ["AA", "AT", "TT"], index=1)
        with col2:
            rs456 = st.selectbox("rs456 (MC4R Gene)", ["CC", "CT", "TT"], index=1)
        
        return {
            'genetic_data': {
                'rs123': rs123,
                'rs456': rs456
            },
            'uploaded_file': uploaded_file
        }

def show_regional_tab():
    """Show regional information input form."""
    st.header("🌍 Regional Information")
    with st.container():
        col1, col2 = st.columns(2)
        with col1:
            country = st.selectbox("Country", ["United States", "India", "China", "Brazil", "Nigeria", "Other"])
            city = st.text_input("City")
        with col2:
            region_type = st.selectbox("Area Type", ["Urban", "Suburban", "Rural"])
            cuisine_pref = st.multiselect(
                "Preferred Cuisines",
                ["Mediterranean", "Asian", "Latin", "European", "Middle Eastern", "African"],
                ["Mediterranean"]
            )
        
        return {
            'location': {
                'country': country,
                'city': city,
                'region_type': region_type
            },
            'cuisine_preferences': cuisine_pref
        }

def show_food_preferences():
    """Show food preference inputs."""
    st.header("🍎 Food Preferences")
    
    # Dietary Restrictions
    dietary_restrictions = st.multiselect(
        "Dietary Restrictions",
        ["Vegetarian", "Vegan", "Gluten-Free", "Dairy-Free", "Nut-Free", "Keto", "Paleo"],
        help="Select all that apply"
    )
    
    # Preferred Cuisines
    cuisines = [
        "Italian", "Indian", "Chinese", "Mexican", "Mediterranean",
        "Japanese", "Thai", "American", "Middle Eastern", "Other"
    ]
    preferred_cuisines = st.multiselect(
        "Preferred Cuisines",
        cuisines,
        default=["Indian", "Chinese"],
        help="Select your favorite cuisines"
    )
    
    # Food Preferences
    st.subheader("Food Preferences")
    col1, col2 = st.columns(2)
    with col1:
        spicy_food = st.slider("Spiciness Preference", 0, 5, 2, 
                             help="0 = No spice, 5 = Very spicy")
    with col2:
        meal_prep_time = st.select_slider(
            "Meal Prep Time",
            options=["<15 min", "15-30 min", "30-45 min", ">45 min"],
            value="30-45 min"
        )
    
    return {
        "dietary_restrictions": dietary_restrictions,
        "preferred_cuisines": preferred_cuisines,
        "spicy_food": spicy_food,
        "meal_prep_time": meal_prep_time
    }

def show_lifestyle():
    """Show lifestyle and mental health inputs."""
    st.header("🧠 Lifestyle & Mental Health")
    
    # Activity Level
    activity_level = st.select_slider(
        "Activity Level",
        options=["Sedentary", "Lightly Active", "Moderately Active", "Very Active", "Extremely Active"],
        help="How active are you on a typical day?"
    )
    
    # Stress Levels
    stress_level = st.slider("Stress Level (1-10)", 1, 10, 5,
                           help="1 = Very Low, 10 = Very High")
    
    # Sleep Quality
    sleep_quality = st.slider("Average Sleep Quality (1-10)", 1, 10, 7,
                            help="1 = Poor, 10 = Excellent")
    
    # Mental Health
    st.subheader("Mental Well-being")
    mental_health = {
        "anxiety": st.checkbox("Experience anxiety"),
        "depression": st.checkbox("Experience depression"),
        "stress_eating": st.checkbox("Tend to eat when stressed"),
        "sleep_issues": st.checkbox("Have trouble sleeping")
    }
    
    return {
        "activity_level": activity_level,
        "stress_level": stress_level,
        "sleep_quality": sleep_quality,
        "mental_health": mental_health
    }

def show_personal_profile():
    """Show personal profile inputs."""
    st.header("👥 Personal Profile")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # Basic Info
        name = st.text_input("Full Name")
        age = st.number_input("Age", min_value=1, max_value=120, value=30)
        gender = st.selectbox(
            "Gender",
            ["Male", "Female", "Non-binary", "Prefer not to say"]
        )
        
    with col2:
        # Health Metrics
        height = st.number_input("Height (cm)", min_value=100, max_value=250, value=170)
        weight = st.number_input("Weight (kg)", min_value=30, max_value=300, value=70)
        
        # Health Goals
        health_goal = st.selectbox(
            "Primary Health Goal",
            ["Weight Loss", "Muscle Gain", "Maintenance", "Improve Energy", "General Health"]
        )
    
    # Additional Health Info
    st.subheader("Health Information")
    health_conditions = st.multiselect(
        "Existing Health Conditions",
        ["Diabetes", "High Blood Pressure", "Heart Disease", "PCOS", "Thyroid", "None"]
    )
    
    medications = st.text_area("Current Medications", 
                             placeholder="List any medications you're currently taking")
    
    return {
        "name": name,
        "age": age,
        "gender": gender,
        "height": height,
        "weight": weight,
        "health_goal": health_goal,
        "health_conditions": health_conditions,
        "medications": medications
    }

def main():
    st.title("🍏 NutriGenome - Personalized Diet Recommender")
    st.markdown("Get personalized diet recommendations based on your unique profile")
    
    # Initialize models on first run
    if 'models' not in st.session_state:
        st.session_state.models = initialize_models()
    
    # Initialize session state for form navigation
    if 'current_step' not in st.session_state:
        st.session_state.current_step = 1
    
    # Form steps
    steps = ["🧬 Genetics", "🌍 Region", "🍎 Food", "🧠 Lifestyle", "👥 Profile"]
    
    # Create form
    with st.form("user_profile"):
        # Progress bar
        progress = st.progress((st.session_state.current_step) / len(steps))
        
        # Show current step
        st.subheader(steps[st.session_state.current_step - 1])
        
        # Get inputs based on current step
        form_data = {}
        if st.session_state.current_step == 1:
            form_data["genetic"] = show_genetic_tab()
        elif st.session_state.current_step == 2:
            form_data["regional"] = show_regional_tab()
        elif st.session_state.current_step == 3:
            form_data["food"] = show_food_preferences()
        elif st.session_state.current_step == 4:
            form_data["lifestyle"] = show_lifestyle()
        else:
            form_data["profile"] = show_personal_profile()
        
        # Navigation buttons
        col1, col2, col3 = st.columns([1, 2, 1])
        
        with col1:
            if st.session_state.current_step > 1:
                if st.form_submit_button("⬅️ Previous"):
                    st.session_state.current_step -= 1
                    st.rerun()
        
        with col2:
            if st.session_state.current_step < len(steps):
                if st.form_submit_button("Next ➡️"):
                    # Validate current step before proceeding
                    if validate_inputs(form_data):
                        st.session_state.current_step += 1
                        st.rerun()
                    else:
                        st.error("Please fill in all required fields.")
            else:
                submitted = st.form_submit_button(
                    "🚀 Generate My Diet Plan",
                    type="primary",
                    use_container_width=True
                )
                if submitted and validate_inputs(form_data):
                    handle_form_submission()
        
        with col3:
            if st.session_state.current_step > 1:
                if st.form_submit_button("🔄 Reset Form"):
                    st.session_state.current_step = 1
                    st.rerun()
    
    # Process form submission
    if submitted:
        with st.spinner("🧠 Analyzing your profile and generating recommendations..."):
            try:
                # Process genetic data
                genetic_risk = st.session_state.models['genetic'].predict(form_data['genetic'])
                
                # Process regional data
                regional_recommendations = st.session_state.models['regional'].get_recommendations(
                    form_data['regional']['location'],
                    form_data['regional']['cuisine_preferences']
                )
                
                # Combine recommendations
                st.success("✅ Analysis complete! Here's your personalized diet plan:")
                
                # Display results in a clean layout
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### 🧬 Genetic Insights")
                    st.markdown(f"**Risk Level:** {genetic_risk['risk_level']}")
                    st.markdown(genetic_risk['interpretation'])
                    
                    st.markdown("### 🌍 Regional Recommendations")
                    for rec in regional_recommendations[:3]:  # Show top 3
                        st.markdown(f"- {rec}")
                
                with col2:
                    st.markdown("### 🍽️ Recommended Meals")
                    meals = st.session_state.models['food'].recommend(
                        dietary_needs=genetic_risk['dietary_needs'],
                        cuisine_prefs=form_data['regional']['cuisine_preferences']
                    )
                    for meal in meals[:3]:  # Show top 3 meals
                        with st.expander(meal['name']):
                            st.markdown(f"**Ingredients:** {', '.join(meal['ingredients'])}")
                            st.markdown(f"**Nutrition:** {meal['nutrition_info']}")
                            
            except Exception as e:
                st.error(f"❌ Error generating recommendations: {str(e)}")
                st.error("Please check your inputs and try again.")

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
