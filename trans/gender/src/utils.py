import pandas as pd

def load_data(filepath):
    """Load and preprocess the dataset."""
    try:
        df = pd.read_csv(filepath)
        print(f"✅ Loaded {len(df)} rows from {filepath}")
        return df
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return None

def preview_data(df):
    """Display basic information about the dataset."""
    if df is None or df.empty:
        print("No data to display")
        return
        
    print(f"\n📊 Dataset Overview:")
    print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
    
    print("\n🔍 First 5 rows:")
    print(df.head())
    
    print("\n📝 Data Types:")
    print(df.dtypes)
    
    print("\n🔢 Numeric Columns Summary:")
    print(df.describe())

def preprocess_data(df):
    """Preprocess the dataset for modeling."""
    if df is None or df.empty:
        return None, None, None
    
    # Select features and targets
    features = ["age", "BMI", "lean_mass_pct", "bmr_kcal", "tdee_kcal", 
                "hormone_stage", "assigned_sex", "gender_identity"]
    targets = ["protein_g", "calcium_mg"]
    
    # Ensure all required columns exist
    missing_cols = [col for col in features + targets if col not in df.columns]
    if missing_cols:
        print(f"⚠️  Missing columns: {missing_cols}")
        return None, None, None
    
    # Encode categorical columns
    df_encoded = df.copy()
    for col in ["gender_identity", "assigned_sex"]:
        if col in df_encoded.columns:
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
    
    # Fill missing values
    for col in features:
        if df_encoded[col].dtype in ['int64', 'float64']:
            df_encoded[col] = df_encoded[col].fillna(df_encoded[col].mean())
    
    X = df_encoded[features]
    y = df_encoded[targets]
    
    return X, y, features, targets
