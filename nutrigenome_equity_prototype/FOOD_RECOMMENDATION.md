# Food Recommendation System

## Overview
The Food Recommendation System is a content-based recommender that suggests recipes based on nutritional requirements and ingredient preferences. It's integrated into the NutriGenome Equity API as the 5th model in the multimodal system.

## Features

- **Nutrition-Based Recommendations**: Finds recipes matching specific nutritional profiles
- **Ingredient Filtering**: Allows filtering by required ingredients
- **k-NN Algorithm**: Uses cosine similarity to find the most similar recipes
- **RESTful API**: Easy integration with other services

## Model Architecture

### Data Flow
1. **Input**: Nutritional values (9 parameters) + optional ingredient filters
2. **Processing**:
   - Scales input features using StandardScaler
   - Finds k-nearest neighbors using cosine similarity
   - Filters results based on ingredient requirements
3. **Output**: List of recommended recipes with details

### Key Components

#### 1. FoodRecommender Class
- Handles model initialization and data loading
- Implements the k-NN recommendation logic
- Processes and formats recipe data

#### 2. API Endpoints
- `POST /api/v1/recommend_food`: Get food recommendations
- `GET /api/v1/food_model_info`: Get information about the model

## Integration with Multimodal System

The Food Recommendation System is the 5th model in the NutriGenome Equity multimodal architecture:

1. **Genetic Model**: Analyzes genetic predispositions
2. **Regional Diet Model**: Considers cultural and regional food preferences
3. **Mental Health Model**: Recommends foods for mental well-being
4. **[Your 4th Model]**: [Brief description]
5. **Food Recommendation**: Suggests recipes based on nutritional needs

## Example Usage

### Request
```http
POST /api/v1/recommend_food
Content-Type: application/json

{
  "nutrition": {
    "calories": 500,
    "fat": 20,
    "saturated_fat": 5,
    "cholesterol": 50,
    "sodium": 800,
    "carbs": 60,
    "fiber": 8,
    "sugar": 15,
    "protein": 25
  },
  "ingredients": ["chicken", "rice"],
  "top_k": 3
}
```

### Response
```json
{
  "request_id": "req_123",
  "recommendations": [
    {
      "id": 1234,
      "name": "Chicken and Rice Bowl",
      "ingredients": ["chicken breast", "brown rice", "olive oil", "garlic"],
      "nutrition": {
        "calories": 480,
        "fat": 18,
        "saturated_fat": 4,
        "cholesterol": 45,
        "sodium": 780,
        "carbs": 55,
        "fiber": 7,
        "sugar": 12,
        "protein": 27
      },
      "cook_time": 30,
      "servings": 2
    }
    // ... more recommendations
  ]
}
```

## Setup Instructions

1. **Prerequisites**
   - Python 3.8+
   - Required packages (install via `pip install -r requirements.txt`)
   - Dataset file: `data/food_dataset.csv.gz`

2. **Environment Variables**
   - `DATASET_PATH`: Path to the food dataset (default: `data/food_dataset.csv.gz`)

3. **Running the API**
   ```bash
   uvicorn main:app --reload
   ```
   Access the API documentation at `http://localhost:8000/docs`

## Performance

- **Training Time**: [Time taken to train the model]
- **Inference Time**: [Average time per prediction]
- **Accuracy**: [Model accuracy metrics if available]

## Future Improvements

- Add more sophisticated filtering options (cuisine type, cooking time, etc.)
- Implement user preferences and history
- Add image support for recipes
- Improve ingredient matching with synonyms and fuzzy matching
- Add dietary restriction filters (vegan, gluten-free, etc.)
