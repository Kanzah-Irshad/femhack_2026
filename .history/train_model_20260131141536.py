# # train_model.py

# import pandas as pd
# import os
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler
# from sklearn.ensemble import RandomForestClassifier
# from sklearn.metrics import classification_report, confusion_matrix
# import joblib

# # 1. Load data
# data = pd.read_csv(r"C:\Users\pc\OneDrive\Desktop\student_dropout_ml\data\xAPI-Edu-Data.csv")
# print("Columns in dataset:", data.columns)

# # 2. Clean data
# # Drop rows where 'Class' is NaN or unexpected
# valid_classes = ["Low", "Medium", "High"]
# data = data[data["Class"].isin(valid_classes)]
# data = data.dropna(subset=["Class"])  # Extra safety

# # 3. Split features and target
# X = data.drop(columns=["Class"])
# y = data["Class"].map({"Low": 0, "Medium": 1, "High": 2})

# # 4. Train-test split
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42, stratify=y
# )

# # 5. Scale features
# scaler = StandardScaler()
# X_train_scaled = scaler.fit_transform(X_train)
# X_test_scaled = scaler.transform(X_test)

# # 6. Train Random Forest
# clf = RandomForestClassifier(n_estimators=200, random_state=42)
# clf.fit(X_train_scaled, y_train)

# # 7. Evaluate
# y_pred = clf.predict(X_test_scaled)
# print("Classification Report:\n", classification_report(y_test, y_pred))
# print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

# # 8. Save model and scaler
# os.makedirs("training", exist_ok=True)
# joblib.dump(clf, "training/rf_model.pkl")
# joblib.dump(scaler, "training/scaler.pkl")

# print("Model and scaler saved successfully!")
import pandas as pd

data = pd.read_csv(r"C:\Users\pc\OneDrive\Desktop\student_dropout_ml\data\xAPI-Edu-Data.csv")
print("Unique values in Class column:", data["Class"].unique())