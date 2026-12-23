import joblib
import pandas as pd

# Load saved model
model = joblib.load(
    "backend/models/heart_logistic_pipeline.joblib"
)

# Sample patient data
sample = pd.DataFrame([{
    "age": 55,
    "sex": 1,
    "cp": 0,
    "trestbps": 140,
    "chol": 250,
    "fbs": 0,
    "restecg": 1,
    "thalach": 150,
    "exang": 0,
    "oldpeak": 1.5,
    "slope": 1,
    "ca": 0,
    "thal": 2
}])

# Predict class
prediction = model.predict(sample)[0]

# Predict probability
probabilities = model.predict_proba(sample)[0]

print("Prediction:", prediction)
print("Probabilities:", probabilities)

if prediction == 1:
    print("Model classification: Disease class")
else:
    print("Model classification: No disease class")