import pandas as pd
import numpy as np

# Load the CSV files
table4 = pd.read_csv('20240401_Table4ActivelyManagedvsNot_Ho.csv')
table5 = pd.read_csv('20240401_table5GAHTvsGAS_Ho.csv')
table6 = pd.read_csv('20240401_table6GAHT_Ho.csv')

# Add source identifiers
table4['source'] = 'table4'
table5['source'] = 'table5'
table6['source'] = 'table6'

# Standardize column names for merging
table5 = table5.rename(columns={
    'Index_age': 'age',
    'Index_BMI': 'BMI',
    'Average_index_BMI': 'avg_BMI'
})

table6 = table6.rename(columns={
    'Index_age': 'age',
    'Index_BMI': 'BMI',
    'Average_index_BMI': 'avg_BMI',
    'GAHT_type': 'hormone_type'
})

# Merge tables on common columns
merged = pd.concat([table4, table5, table6], ignore_index=True)

def map_gender_identity(row):
    """
    Map gender identity to standardized categories with dietary considerations.
    Returns a tuple of (gender_identity, assigned_sex, dietary_group)
    """
    if pd.isna(row.get('Gender_identity')):
        return None, None, None
    
    gender = str(row['Gender_identity']).lower()
    ehr_sex = str(row.get('EHR_reported_sex', '')).lower()
    
    # Determine gender identity
    if any(term in gender for term in ['estrogen', 'mtf', 'male-to-female', 'trans woman', 'transwoman']):
        gender_id = 'transfeminine'
        assigned_sex = 'male'
    elif any(term in gender for term in ['testosterone', 'ftm', 'female-to-male', 'trans man', 'transman']):
        gender_id = 'transmasculine'
        assigned_sex = 'female'
    elif any(term in gender for term in ['non-binary', 'nonbinary', 'genderqueer', 'gender fluid', 'genderfluid']):
        gender_id = 'non-binary'
        # For non-binary, use EHR sex if available, otherwise default to assigned sex at birth if known
        assigned_sex = ehr_sex if ehr_sex in ['male', 'female'] else 'unknown'
    elif 'female' in gender or 'woman' in gender:
        gender_id = 'cisgender_female'
        assigned_sex = 'female'
    elif 'male' in gender or 'man' in gender:
        gender_id = 'cisgender_male'
        assigned_sex = 'male'
    else:
        gender_id = 'other'
        assigned_sex = ehr_sex if ehr_sex in ['male', 'female'] else 'unknown'
    
    # Determine dietary group based on hormone profile and transition status
    if gender_id in ['cisgender_male', 'transmasculine'] and (row.get('hormone_stage', 0) >= 2 or gender_id == 'cisgender_male'):
        dietary_group = 'testosterone_dominant'
    elif gender_id in ['cisgender_female', 'transfeminine'] and (row.get('hormone_stage', 0) == 1 or gender_id == 'cisgender_female'):
        dietary_group = 'estrogen_dominant'
    elif gender_id == 'non-binary':
        # For non-binary individuals, base on hormone therapy if any
        if row.get('hormone_stage') == 1:  # On estrogen
            dietary_group = 'estrogen_dominant'
        elif row.get('hormone_stage') == 2:  # On testosterone
            dietary_group = 'testosterone_dominant'
        else:
            # If no hormone therapy, use assigned sex if known
            dietary_group = f"non_binary_{assigned_sex}_dominant" if assigned_sex != 'unknown' else 'non_binary_unknown'
    else:
        dietary_group = 'pre_hormone_or_other'
    
    return gender_id, assigned_sex, dietary_group

# Process hormone stage
def get_hormone_stage(row):
    if 'hormone_type' not in row or pd.isna(row.get('hormone_type')):
        return 0  # No hormone
    
    hormone = str(row['hormone_type']).lower()
    if 'estrogen' in hormone:
        return 1  # estrogen start
    elif 'testosterone' in hormone:
        return 2  # testosterone start
    # Note: Long-term hormone use (≥ 1 year) would require duration data which isn't visible in column names
    return 0

# Process gender and get comprehensive identity information
gender_info = merged.apply(map_gender_identity, axis=1, result_type='expand')
gender_info.columns = ['gender_identity', 'assigned_sex', 'dietary_group']

# Create final dataframe
df = pd.DataFrame()
df['user_id'] = merged['Row_number']
df = pd.concat([df, gender_info], axis=1)
df['hormone_stage'] = merged.apply(get_hormone_stage, axis=1)
df['age'] = merged.get('age', np.nan)
df['BMI'] = merged.get('BMI', np.nan)

def calculate_nutritional_needs(row):
    """
    Calculate comprehensive nutritional needs based on gender identity, hormone status, and other factors.
    Returns a dictionary with all calculated nutritional values.
    """
    if pd.isna(row.get('BMI')) or pd.isna(row.get('age')):
        return {}
    
    try:
        bmi = float(row['BMI'])
        age = float(row['age'])
        
        # Calculate base metabolic rate (BMR) using Mifflin-St Jeor Equation
        # First estimate weight from BMI (using average height)
        avg_height_m = 1.7  # Average height in meters
        weight_kg = bmi * (avg_height_m ** 2)
        
        # Determine BMR based on hormone profile
        if row['dietary_group'] == 'testosterone_dominant':
            # Higher BMR for testosterone-dominant individuals
            bmr = (10 * weight_kg) + (6.25 * (avg_height_m * 100)) - (5 * age) + 5
            protein_multiplier = 1.6  # Higher protein for muscle maintenance
        elif row['dietary_group'] == 'estrogen_dominant':
            bmr = (10 * weight_kg) + (6.25 * (avg_height_m * 100)) - (5 * age) - 161
            protein_multiplier = 1.4
        else:  # Non-binary or other
            bmr = (10 * weight_kg) + (6.25 * (avg_height_m * 100)) - (5 * age) - 80
            protein_multiplier = 1.5
        
        # Adjust for activity level (using moderate activity as default)
        activity_factor = 1.55
        tdee = bmr * activity_factor
        
        # Calculate macronutrients (in grams)
        protein_g = round((weight_kg * protein_multiplier), 1)
        fat_g = round(((tdee * 0.25) / 9), 1)  # 25% of calories from fat
        carbs_g = round((tdee - (protein_g * 4) - (fat_g * 9)) / 4, 1)  # Remaining calories from carbs
        
        # Calculate micronutrients
        calcium_mg = 1000  # Base calcium
        iron_mg = 8 if row['dietary_group'] == 'testosterone_dominant' else 18  # Higher iron needs for estrogen-dominant
        
        # Adjust for hormone therapy
        if row['hormone_stage'] > 0:  # On hormone therapy
            calcium_mg += 200  # Increased calcium needs for bone health
            if row['hormone_stage'] == 1:  # On estrogen
                iron_mg = 8  # Lower iron needs on estrogen
        
        # Calculate lean mass percentage
        sexnum = 1 if row['gender_identity'] in ['transfeminine', 'cisgender_female'] else 0
        lean_mass_pct = 100 - (1.2 * bmi + 0.23 * age - 10.8 * sexnum - 5.4)
        
        return {
            'lean_mass_pct': round(lean_mass_pct, 1),
            'bmr_kcal': round(bmr, 0),
            'tdee_kcal': round(tdee, 0),
            'protein_g': protein_g,
            'fat_g': fat_g,
            'carbs_g': carbs_g,
            'calcium_mg': calcium_mg,
            'iron_mg': iron_mg,
            'fiber_g': 25 if row['gender_identity'] in ['transfeminine', 'cisgender_female'] else 38,
            'water_ml': int(weight_kg * 35)  # 35ml per kg of body weight
        }
        
    except (ValueError, TypeError) as e:
        print(f"Error calculating nutritional needs: {e}")
        return {}

# Calculate target protein and calcium
def calculate_targets(row):
    if 'weight' in merged.columns and not pd.isna(row.get('weight')):
        weight = float(row['weight'])
        target_protein_g = 1.2 * weight
    else:
        # Estimate weight from BMI if not available
        if not pd.isna(row['BMI']) and not pd.isna(row['age']):
            # Using average height for adults (1.7m) to estimate weight
            estimated_weight = float(row['BMI']) * (1.7 ** 2)
            target_protein_g = 1.2 * estimated_weight
        else:
            target_protein_g = np.nan
    
    hormone_stage = row.get('hormone_stage', 0)
    target_calcium_mg = 1000 + 100 * hormone_stage
    
    return pd.Series([target_protein_g, target_calcium_mg])

# Add target calculations
df[['target_protein_g', 'target_calcium_mg']] = df.apply(calculate_targets, axis=1)

# Add constant columns
df['region'] = 'Utah'
df['notes_source'] = 'ICPSR_Utah_TGD'

# Drop rows with missing age or BMI
df = df.dropna(subset=['age', 'BMI']).reset_index(drop=True)

# Ensure all required columns are present
required_columns = [
    'user_id', 'gender_identity', 'assigned_sex', 'dietary_group', 
    'hormone_stage', 'age', 'BMI', 'lean_mass_pct', 'bmr_kcal',
    'tdee_kcal', 'protein_g', 'fat_g', 'carbs_g', 'calcium_mg',
    'iron_mg', 'fiber_g', 'water_ml', 'region', 'notes_source'
]

# Add any missing columns with NaN values
for col in required_columns:
    if col not in df.columns:
        df[col] = np.nan

# Reorder columns
df = df[required_columns]

# Save to CSV
df.to_csv('gender_sample.csv', index=False)
print("Processing complete. Output saved to gender_sample.csv")
print(f"Total rows processed: {len(df)}")
print("\nSample of the output:")
print(df.head())
