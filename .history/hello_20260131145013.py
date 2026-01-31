# filename: student_dropout_prediction_app.py

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import io

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

st.set_page_config(page_title="Student Dropout Prediction", layout="wide")
st.title("🎓 Student Dropout Prediction App")

# ------------------ Load dataset ------------------
@st.cache_data
def load_data():
    data = pd.read_csv('./data/xAPI-Edu-Data.csv')
    return data

data = load_data()

# ------------------ Dataset preview ------------------
st.subheader("Dataset Preview")
st.dataframe(data.head())

st.subheader("Dataset Info")
buffer = io.StringIO()
data.info(buf=buffer)
s = buffer.getvalue()
st.text(s)

st.subheader("Missing Values Check")
st.write(data.isnull().sum())

# ------------------ Handle missing values ------------------
numeric_cols = data.select_dtypes(include=np.number).columns
categorical_cols = data.select_dtypes(include='object').columns

for col in numeric_cols:
    data[col].fillna(data[col].median(), inplace=True)

for col in categorical_cols:
    data[col].fillna(data[col].mode()[0], inplace=True)

# ------------------ Encode categorical variables ------------------
le_dict = {}
for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    le_dict[col] = le  # store encoder for input later

# ------------------ Correlation analysis ------------------
if st.checkbox("Show Correlation Heatmap"):
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(data.corr(), annot=True, cmap='coolwarm', ax=ax)
    st.pyplot(fig)

# ------------------ Split dataset ------------------
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ------------------ Train model ------------------
@st.cache_resource
def train_model(X_train, y_train):
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    return model

model = train_model(X_train, y_train)

# ------------------ Model evaluation ------------------
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.subheader("Model Performance")
st.metric("Mean Squared Error (MSE)", f"{mse:.2f}")
st.metric("R^2 Score", f"{r2:.2f}")

# ------------------ Feature Importance ------------------
if st.checkbox("Show Feature Importance"):
    feat_importances = pd.Series(model.feature_importances_, index=X.columns)
    feat_importances = feat_importances.sort_values()
    fig, ax = plt.subplots(figsize=(10,6))
    feat_importances.plot(kind='barh', ax=ax)
    ax.set_title("Feature Importance")
    st.pyplot(fig)

# ------------------ Prediction Form ------------------
st.subheader("Predict Student Dropout / Risk Level")
user_input = {}

with st.form("prediction_form"):
    for col in X.columns:
        if col in categorical_cols:
            options = list(le_dict[col].classes_)
            val = st.selectbox(f"{col}", options)
            user_input[col] = le_dict[col].transform([val])[0]
        else:
            val = st.number_input(
                f"{col}",
                float(X[col].min()),
                float(X[col].max()),
                float(X[col].median())
            )
            user_input[col] = val
    submitted = st.form_submit_button("Predict")

if submitted:
    input_array = np.array([list(user_input.values())])
    input_scaled = scaler.transform(input_array)
    prediction = model.predict(input_scaled)[0]
    
    st.success(f"✅ Predicted Target Value: {prediction:.2f}")
    
    # ------------------ Convert prediction to dropout risk ------------------
    # Adjust thresholds based on your dataset's target distribution
    if prediction < 40:
        risk = "Low"
        color = "green"
    elif prediction < 70:
        risk = "Medium"
        color = "orange"
    else:
        risk = "High"
        color = "red"
    
    st.markdown(
        f"### 🔥 Dropout Risk: <span style='color:{color}'>{risk}</span>",
        unsafe_allow_html=True
    )
