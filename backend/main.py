import joblib
import pandas as pd
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.middleware.cors import CORSMiddleware


# Load trained model
BASE_DIR = Path(__file__).resolve().parent

model = joblib.load(
    BASE_DIR / "models" / "heart_logistic_pipeline.joblib"
)




app = FastAPI(
    title="Heart Disease Classification API",
    description="Machine Learning Classification Service",
    version="1.0"
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Input data structure
class PatientData(BaseModel):
    age: int = Field(ge=1, le=120)
    sex: int = Field(ge=0, le=1)
    cp: int = Field(ge=1, le=4)
    trestbps: int = Field(gt=0)
    chol: int = Field(gt=0)
    fbs: int = Field(ge=0, le=1)
    restecg: int = Field(ge=0, le=2)
    thalach: int = Field(gt=0)
    exang: int = Field(ge=0, le=1)
    oldpeak: float
    slope: int = Field(ge=1, le=3)
    ca: int = Field(ge=0, le=3)
    thal: int = Field(ge=3, le=7)


@app.get("/")
def home():
    return {"message": "Heart Disease API is running"}


@app.post("/predict")
def predict(data: PatientData):

    try:
        input_data = pd.DataFrame([data.model_dump()])

        prediction = int(model.predict(input_data)[0])

        probabilities = model.predict_proba(input_data)[0]

        return {
            "prediction": prediction,
            "class_0_probability": round(float(probabilities[0]), 4),
            "class_1_probability": round(float(probabilities[1]), 4)
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False
    )