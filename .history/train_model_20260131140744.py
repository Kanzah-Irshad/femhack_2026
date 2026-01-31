# train_model.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os

# 1. Load data
data = pd.read_csv(r"C:\Users\pc\OneDrive\Desktop\student_dropout_ml\data\xAPI-Edu-Data.csv")

# 2. Clean 'Class' column and map to numeric
data["Class"] = data["Class"].str.strip().str.capitalize()  # remove extra spaces & fix case
data["Class"] = data["Class"].map({"Low": 0, "Medium": 1, "High": 2})

# 3. Drop rows where mapping failed (NaN)
data = data.dropna(subset=["Class"])

# 4. Split into features and target
X = data.drop(columns=["Class"])
y = data["Class"]

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 6. Scaling features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 7. Train Random Forest Classifier
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train_scaled, y_train)

# 8. Evaluate model
y_pred = clf.predict(X_test_scaled)
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 9. Ensure training folder exists
os.makedirs("training", exist_ok=True)

# 10. Save model and scaler
joblib.dump(clf, "training/rf_model.pkl")
joblib.dump(scaler, "training/scaler.pkl")

print("Model and scaler saved successfully!")
