import pandas as pd

# مسیر دیتاست
file_path = "data/heart_disease/processed.cleveland.data"

# نام ستون‌ها مطابق مستندات دیتاست UCI
columns = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
    "target"
]

# خواندن داده‌ها و شناسایی مقادیر گمشده
df = pd.read_csv(
    file_path,
    names=columns,
    na_values="?"
)

# 1. ابعاد دیتاست
print("\n========== DATASET SHAPE ==========")
print(df.shape)

# 2. پنج رکورد اول
print("\n========== FIRST 5 ROWS ==========")
print(df.head())

# 3. اطلاعات ستون‌ها
print("\n========== DATASET INFO ==========")
df.info()

# 4. مقادیر گمشده
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# 5. توزیع برچسب هدف
print("\n========== TARGET DISTRIBUTION ==========")
print(df["target"].value_counts().sort_index())

# 6. آمار توصیفی
print("\n========== STATISTICAL SUMMARY ==========")
print(df.describe())