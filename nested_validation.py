import pandas as pd

from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV,
    cross_validate
)

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier


# 1. Load dataset

file_path = "data/heart_disease/processed.cleveland.data"

columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]

df = pd.read_csv(file_path, names=columns, na_values="?")

df["target"] = (df["target"] > 0).astype(int)

X = df.drop("target", axis=1)
y = df["target"]


# 2. Preprocessing

numerical_features = [
    "age", "trestbps", "chol",
    "thalach", "oldpeak", "ca"
]

categorical_features = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "thal"
]

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# 3. Define models and parameter grids

models = {
    "Logistic Regression": {
        "model": LogisticRegression(
            max_iter=1000,
            solver="liblinear",
            random_state=42
        ),
        "params": {
            "model__C": [0.01, 0.1, 1, 10, 100],
            "model__class_weight": [None, "balanced"]
        }
    },

    "KNN": {
        "model": KNeighborsClassifier(),
        "params": {
            "model__n_neighbors": [3, 5, 7, 9, 11],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2]
        }
    },

    "Random Forest": {
        "model": RandomForestClassifier(
            random_state=42,
            n_jobs=1
        ),
        "params": {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 3, 5, 8],
            "model__min_samples_leaf": [1, 2],
            "model__max_features": ["sqrt", None]
        }
    }
}


# 4. Define nested cross-validation

outer_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

inner_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=43
)

scoring = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc"
]

results = []


# 5. Train and evaluate each model

for name, config in models.items():

    print("\n" + "=" * 55)
    print(f"Evaluating: {name}")
    print("=" * 55)

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", config["model"])
    ])

    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid=config["params"],
        scoring="roc_auc",
        cv=inner_cv,
        n_jobs=1,
        refit=True
    )

    scores = cross_validate(
        grid_search,
        X,
        y,
        cv=outer_cv,
        scoring=scoring,
        n_jobs=1,
        return_estimator=True
    )

    result = {"Model": name}

    for metric in scoring:

        values = scores[f"test_{metric}"]

        result[metric] = values.mean()
        result[f"{metric}_std"] = values.std()

        print(
            f"{metric}: "
            f"{values.mean():.4f} "
            f"+/- {values.std():.4f}"
        )

    print("\nBest parameters in each outer fold:")

    for i, estimator in enumerate(scores["estimator"], start=1):
        print(f"Fold {i}: {estimator.best_params_}")

    results.append(result)


# 6. Save results

results_df = pd.DataFrame(results)

print("\n========== FINAL NESTED CV RESULTS ==========")

print(results_df.to_string(
    index=False,
    float_format=lambda x: f"{x:.4f}"
))

results_df.to_csv(
    "nested_validation_results.csv",
    index=False
)

print("\nResults saved successfully.")