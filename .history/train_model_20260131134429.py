# train_model.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import os

# Ensure folders exist
os.makedirs("training", exist_ok=True)

# 1. Load preprocessed data
data_path = r"C:\Users\pc\OneDrive\Desktop\student_dropout_ml\data\xAPI-Edu-Data.csv"
data = pd.read_csv(data_path)

# Drop rows where the target 'Class' is missing
data = data.dropna(subset=["Class"])

# 2. Split into features and target
X = data.drop(columns=["Class"])
y = data["Class"].map({"Low": 0, "Medium": 1, "High": 2})  # Convert to numeric labels

# 3. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Scaling features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 5. Train Random Forest Classifier
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X_train_scaled, y_train)

# 6. Evaluate model
y_pred = clf.predict(X_test_scaled)
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# 7. Save model and scaler
joblib.dump(clf, "training/rf_model.pkl")
joblib.dump(scaler, "training/scaler.pkl")

print("Model and scaler saved successfully!")
