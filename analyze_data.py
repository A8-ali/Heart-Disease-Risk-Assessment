import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os 

os.makdir("charts",exist_ok=True)
# Load dataset
file_path = "data/heart_disease/processed.cleveland.data"

columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]

df = pd.read_csv(file_path, names=columns, na_values="?")

# Convert target to binary
df["target"] = (df["target"] > 0).astype(int)

# Visualization settings
sns.set_theme(style="whitegrid")

# 1. Target distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="target")
plt.title("Heart Disease Distribution")
plt.xlabel("Target (0 = No Disease, 1 = Disease)")
plt.ylabel("Number of Samples")
plt.savefig("target_distribution.png")
plt.show()

# 2. Numerical features distribution
numerical_features = [
    "age", "trestbps", "chol", "thalach", "oldpeak"
]

for feature in numerical_features:
    plt.figure(figsize=(8, 5))

    sns.histplot(
        data=df,
        x=feature,
        hue="target",
        bins=20,
        kde=True,
        element="step"
    )

    plt.title(f"{feature} Distribution by Target")
    plt.tight_layout()
    plt.savefig(f"charts/{feature}_distribution.png")
    plt.show()

# 3. Categorical features distribution
categorical_features = [
    "sex", "cp", "fbs", "restecg",
    "exang", "slope", "ca", "thal"
]

for feature in categorical_features:
    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x=feature,
        hue="target"
    )

    plt.title(f"{feature} vs Heart Disease")
    plt.xlabel(feature)
    plt.ylabel("Number of Samples")
    plt.tight_layout()
    plt.savefig(f"{feature}_comparison.png")
    plt.show()

print("All charts generated successfully.")