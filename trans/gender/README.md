# Gender-Based Nutrition Prediction Model

This project implements a machine learning model to predict personalized daily nutrient recommendations (protein and calcium) based on gender identity, hormone stage, and physiological factors.

## Project Structure

```
gender/
├── data/                   # Dataset storage
│   └── gender_sample.csv   # Sample dataset
├── models/                 # Trained models
│   └── gender_nutrition_model.pkl
├── src/                    # Source code
│   ├── train_gender_model.py
│   ├── predict_gender_nutrition.py
│   └── utils.py
└── requirements.txt        # Python dependencies
```

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Place your dataset in the `data/` directory

## Usage

### Training the Model

```bash
python src/train_gender_model.py
```

### Making Predictions

```bash
python src/predict_gender_nutrition.py
```

## Model Details

- **Algorithm**: Random Forest Regressor
- **Features**:
  - Age
  - BMI
  - Lean Mass Percentage
  - Basal Metabolic Rate (BMR)
  - Total Daily Energy Expenditure (TDEE)
  - Hormone Stage
  - Assigned Sex at Birth
  - Gender Identity

- **Targets**:
  - Daily Protein Intake (g)
  - Daily Calcium Intake (mg)

## Notes

- The model requires numeric inputs for all features
- Categorical variables (gender_identity, assigned_sex) are automatically encoded
- Missing values are filled with column means during training
