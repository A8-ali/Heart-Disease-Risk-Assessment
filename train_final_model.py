import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold


# --------------------------------
# 1. Load Dataset
# --------------------------------

columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "num"
]

data_path = "data/heart_disease/processed.cleveland.data"

df = pd.read_csv(
    data_path,
    header=None,
    names=columns,
    na_values="?"
)

X = df.drop(columns=["num"])
y = (df["num"] > 0).astype(int)


# --------------------------------
# 2. Define Features
# --------------------------------

numerical_features = [
    "age", "trestbps", "chol",
    "thalach", "oldpeak", "ca"
]

categorical_features = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "thal"
]


# --------------------------------
# 3. Preprocessing
# --------------------------------

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])


# --------------------------------
# 4. Create Model Pipeline
# --------------------------------

pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(
        max_iter=1000,
        solver="liblinear",
        random_state=42
    ))
])


# --------------------------------
# 5. Hyperparameter Tuning
# --------------------------------

param_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__class_weight": [None, "balanced"]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="roc_auc",
    cv=cv,
    n_jobs=1
)


# --------------------------------
# 6. Train Final Model
# --------------------------------

print("Training final model...")

grid_search.fit(X, y)

best_model = grid_search.best_estimator_

print("\nBest Parameters:")
print(grid_search.best_params_)

print("\nBest CV ROC-AUC:")
print(grid_search.best_score_)


# --------------------------------
# 7. Save Model
# --------------------------------

os.makedirs("backend/models", exist_ok=True)

model_path = "backend/models/heart_logistic_pipeline.joblib"

joblib.dump(best_model, model_path)

print("\nModel saved successfully!")
print("Path:", model_path)