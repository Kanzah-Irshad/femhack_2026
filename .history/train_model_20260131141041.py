# train_model.py (Updated)

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os

# 1. Load dataset
data_path = r"C:\Users\pc\OneDrive\Desktop\student_dropout_ml\data\xAPI-Edu-Data.csv"
data = pd.read_csv(data_path)

# 2. Check column names and clean 'Class' column
print("Columns in dataset:", data.columns)
if 'Class' not in data.columns:
    raise ValueError("No 'Class' column found! Check CSV column names.")

# Clean Class column: strip spaces and lowercase
data['Class'] = data['Class'].astype(str).str.strip().str.lower()
data['Class'] = data['Class'].map({"low": 0, "medium": 1, "high": 2})

# Drop rows where mapping failed (NaN)
data = data.dropna(subset=['Class'])

# 3. Split into features and target
X = data.drop(columns=["Class"])
y = data["Class"]

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Train Random Forest Classifier
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train_scaled, y_train)

# 7. Evaluate model
y_pred = clf.predict(X_test_scaled)
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 8. Save model and scaler
os.makedirs("training", exist_ok=True)
joblib.dump(clf, "training/rf_model.pkl")
joblib.dump(scaler, "training/scaler.pkl")

print("Model and scaler saved successfully!")
