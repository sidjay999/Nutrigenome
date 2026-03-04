from fastapi import APIRouter
from models.regional_model import RegionalDietModel

router = APIRouter()
model = RegionalDietModel()

@router.post("/predict_regional_diet")
def predict_regional_diet(data: dict):
    try:
        region = data.get("region", "Karnataka")
        age = int(data.get("age", 25))
        sex = str(data.get("sex", "1"))
        energy = float(data.get("energy", 2100))
        iron = float(data.get("iron", 12))
        vitc = float(data.get("vitc", 60))
        height = float(data.get("height", 165))
        weight = float(data.get("weight", 60))
        area_type = int(data.get("area_type", 1))

        preds = model.predict(region, age, sex, energy, iron, vitc, height, weight, area_type)

        advice = []
        if preds["Protein_g"] < 50:
            advice.append("Increase protein sources like lentils, chickpeas, soy.")
        if preds["Carbohydrates_g"] > 300:
            advice.append("Cut refined carbs; include millets or whole grains.")
        if preds["Fat_g"] > 80:
            advice.append("Reduce fried foods; prefer nuts and seeds.")

        return {
            "region": region,
            "predictions": preds,
            "advice": advice
        }

    except Exception as e:
        return {"error": str(e)}
