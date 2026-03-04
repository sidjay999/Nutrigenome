from fastapi import APIRouter
from models.mental_model import MentalHealthModel

router = APIRouter()
model = MentalHealthModel()

@router.post("/predict_mental_health")
def predict_mental_health(data: dict):
    sleep = data.get("sleep_hours", 7)
    exercise = data.get("exercise_level", 5)
    diet = data.get("diet_type", 2)
    score = model.predict_score(sleep, exercise, diet)
    
    # Interpret score with lifestyle advice
    if score < 10:
        advice = "Low well-being: improve diet balance and increase physical activity."
    elif score < 18:
        advice = "Moderate well-being: maintain exercise, include more natural foods."
    else:
        advice = "Excellent well-being: sustain current habits."
    
    return {
        "predicted_WellBeing_Score": score,
        "advice": advice
    }
