# filename: house_price_prediction.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ------------------ Step 1: Load dataset ------------------
data = pd.read_csv('C:\Users\pc\OneDrive\Desktop\student_dropout_ml\training\train_model.ipynb')

print("\n--- First 5 rows of dataset ---")
print(data.head())

print("\n--- Dataset info ---")
print(data.info())

print("\n--- Missing values ---")
print(data.isnull().sum())

# ------------------ Step 2: Handle missing values ------------------
# Fill numeric columns with median
numeric_cols = data.select_dtypes(include=np.number).columns
for col in numeric_cols:
    data[col].fillna(data[col].median(), inplace=True)

# Fill categorical columns with mode
categorical_cols = data.select_dtypes(include='object').columns
for col in categorical_cols:
    data[col].fillna(data[col].mode()[0], inplace=True)

# ------------------ Step 3: Encode categorical variables ------------------
le = LabelEncoder()
for col in categorical_cols:
    data[col] = le.fit_transform(data[col])

# ------------------ Step 4: Correlation analysis ------------------
plt.figure(figsize=(12,8))
sns.heatmap(data.corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Matrix")
plt.show()

# ------------------ Step 5: Split dataset ------------------
# Assuming the last column is target
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# Feature scaling (optional but helps some models)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ------------------ Step 6: Train model ------------------
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# ------------------ Step 7: Evaluate model ------------------
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nModel Mean Squared Error: {mse:.2f}")
print(f"Model R^2 Score: {r2:.2f}")

# ------------------ Step 8: Make a new prediction ------------------
# Example: take first row of X_test
sample = X_test[0].reshape(1, -1)
predicted_value = model.predict(sample)
print(f"\nExample prediction for first test sample: {predicted_value[0]}")

# ------------------ Step 9: Feature Importance ------------------
feat_importances = pd.Series(model.feature_importances_, index=data.columns[:-1])
feat_importances.sort_values().plot(kind='barh', figsize=(10,6))
plt.title("Feature Importance")
plt.show()
