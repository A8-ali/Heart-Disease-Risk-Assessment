import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder


# 1. Load dataset

file_path = "data/heart_disease/processed.cleveland.data"

columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]

df = pd.read_csv(
    file_path,
    names=columns,
    na_values="?"
)


# 2. Convert target to binary classification

df["target"] = (df["target"] > 0).astype(int)


# 3. Separate features and target

X = df.drop("target", axis=1)
y = df["target"]


# 4. Define numerical and categorical features

numerical_features = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak",
    "ca"
]

categorical_features = [
    "sex",
    "cp",
    "fbs",
    "restecg",
    "exang",
    "slope",
    "thal"
]


# 5. Numerical preprocessing

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# 6. Categorical preprocessing

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# 7. Combine preprocessing steps

preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# 8. Split dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# 9. Fit preprocessing only on training data

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)


# 10. Display results

print("\n========== DATASET SPLIT ==========")

print("Original dataset:", X.shape)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])


print("\n========== TARGET DISTRIBUTION ==========")

print("Original:")
print(y.value_counts())

print("\nTraining:")
print(y_train.value_counts())

print("\nTesting:")
print(y_test.value_counts())


print("\n========== PROCESSED DATA ==========")

print("X_train:", X_train_processed.shape)
print("X_test:", X_test_processed.shape)

print("\nMissing values after preprocessing:")

print("Train:", pd.isna(X_train_processed).sum())
print("Test:", pd.isna(X_test_processed).sum())

print("\nPreprocessing completed successfully!")