# filename: student_dropout_dashboard.py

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

st.set_page_config(
    page_title="Student Dropout Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------- Sidebar ----------------
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Dashboard", "Prediction", "Feature Importance", "Data Analysis"])

# ---------------- Load Dataset ----------------
@st.cache_data
def load_data():
    data = pd.read_csv('./data/xAPI-Edu-Data.csv')
    return data

data = load_data()

numeric_cols = data.select_dtypes(include=np.number).columns
categorical_cols = data.select_dtypes(include='object').columns

# Fill missing values
for col in numeric_cols:
    data[col].fillna(data[col].median(), inplace=True)
for col in categorical_cols:
    data[col].fillna(data[col].mode()[0], inplace=True)

# Encode categorical
le_dict = {}
for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    le_dict[col] = le

# ---------------- Split & Scale ----------------
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ---------------- Train Model ----------------
@st.cache_resource
def train_model(X_train, y_train):
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    return model

model = train_model(X_train, y_train)
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# ---------------- Pages ----------------
if page == "Dashboard":
    st.title("🎓 Student Dropout Dashboard")
    
    col1, col2 = st.columns(2)
    col1.metric("Model MSE", f"{mse:.2f}")
    col2.metric("R² Score", f"{r2:.2f}")
    
    st.subheader("Dataset Preview")
    st.dataframe(data.head())
    
    if st.checkbox("Show Correlation Heatmap"):
        fig, ax = plt.subplots(figsize=(12,8))
        sns.heatmap(data.corr(), annot=True, cmap='coolwarm', ax=ax)
        st.pyplot(fig)

elif page == "Prediction":
    st.title("🔮 Predict Student Dropout Risk")
    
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
        
        st.success(f"Predicted Target Value: {prediction:.2f}")
        
        # Dropout Risk categorization
        if prediction < 40:
            risk = "Low"
            color = "#28a745"
        elif prediction < 70:
            risk = "Medium"
            color = "#ffc107"
        else:
            risk = "High"
            color = "#dc3545"
        
        st.markdown(
            f"<h2 style='color:{color}'>🔥 Dropout Risk: {risk}</h2>",
            unsafe_allow_html=True
        )

elif page == "Feature Importance":
    st.title("📊 Feature Importance")
    feat_importances = pd.Series(model.feature_importances_, index=X.columns).sort_values()
    fig, ax = plt.subplots(figsize=(10,6))
    feat_importances.plot(kind='barh', ax=ax, color="#1f77b4")
    ax.set_title("Feature Importance")
    st.pyplot(fig)

elif page == "Data Analysis":
    st.title("📝 Data Analysis")
    st.subheader("Missing Values")
    st.write(data.isnull().sum())
    
    st.subheader("Summary Statistics")
    st.dataframe(data.describe())
    
    st.subheader("Categorical Value Counts")
    for col in categorical_cols:
        st.markdown(f"**{col}**")
        st.write(data[col].value_counts())
