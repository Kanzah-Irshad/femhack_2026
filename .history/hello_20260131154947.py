# filename: student_dropout_dashboard_full_dark_ui.py

import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ------------------- Page Config -------------------
st.set_page_config(
    page_title="Student Dropout Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------- Dark Theme CSS -------------------
st.markdown("""
    <style>
    /* App background */
    .stApp {background-color: #121212; color: #E0E0E0;}

    /* Sidebar background and inputs */
    [data-testid="stSidebar"] {
        background-color: #1E1E1E;
        color: #E0E0E0;
    }
    [data-testid="stSidebar"] .css-1d391kg, 
    [data-testid="stSidebar"] .css-1v3fvcr {
        color: #E0E0E0;
    }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #FFFFFF;
    }
    [data-testid="stSidebar"] .st-cb, .st-bx {color:#E0E0E0;}
    
    /* Sidebar inputs */
    [data-baseweb="select"] > div {
        background-color: #2C2C2C;
        color: #E0E0E0;
    }
    input, textarea {
        background-color: #2C2C2C;
        color: #E0E0E0;
    }

    /* Metric cards */
    .metric-container {
        background-color: #1F1F1F;
        border-radius: 15px;
        padding: 20px;
        margin: 10px;
        text-align: center;
    }

    /* Table */
    table {color: #E0E0E0;}
    
    /* Progress bar */
    progress[value] {
        width: 100%;
        height: 25px;
        border-radius: 10px;
        -webkit-appearance: none;
        appearance: none;
    }
    progress[value]::-webkit-progress-bar {background-color: #2c2c2c; border-radius: 10px;}
    progress[value]::-webkit-progress-value {border-radius: 10px;}

    /* Links */
    a {color: #1E90FF;}
    </style>
""", unsafe_allow_html=True)

# ------------------- Sidebar -------------------
st.sidebar.title("🎓 Student Dropout App")
st.sidebar.markdown("### Navigation")
page = st.sidebar.radio("Select Page", ["Dashboard", "Prediction", "Feature Importance", "Data Analysis"])

# ------------------- Load Dataset -------------------
@st.cache_data
def load_data():
    return pd.read_csv('./data/xAPI-Edu-Data.csv')

data = load_data()

numeric_cols = data.select_dtypes(include=np.number).columns
categorical_cols = data.select_dtypes(include='object').columns

# Fill missing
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

# Split & scale
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train model
@st.cache_resource
def train_model(X_train, y_train):
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    return model

model = train_model(X_train, y_train)
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

# ------------------- Dashboard -------------------
if page == "Dashboard":
    st.title("🎓 Student Dropout Dashboard")

    col1, col2, col3 = st.columns(3)
    col1.markdown(f"<div class='metric-container'><h4>MSE</h4><h2>{mse:.2f}</h2></div>", unsafe_allow_html=True)
    col2.markdown(f"<div class='metric-container'><h4>R² Score</h4><h2>{r2:.2f}</h2></div>", unsafe_allow_html=True)
    col3.markdown(f"<div class='metric-container'><h4>Total Students</h4><h2>{len(data)}</h2></div>", unsafe_allow_html=True)

    st.subheader("Dataset Preview")
    st.dataframe(data.head(), use_container_width=True)

    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(12,8))
    sns.heatmap(data.corr(), annot=True, cmap='coolwarm', ax=ax)
    ax.set_facecolor('#121212')
    st.pyplot(fig)

# ------------------- Prediction -------------------
elif page == "Prediction":
    st.title("🔮 Predict Student Dropout Risk")
    st.subheader("Input Student Data")

    input_data = {}
    with st.sidebar.form("input_form"):
        st.write("### Fill Student Information")
        for col in X.columns:
            if col in categorical_cols:
                options = list(le_dict[col].classes_)
                val = st.selectbox(f"{col}", options)
                input_data[col] = le_dict[col].transform([val])[0]
            else:
                val = st.number_input(
                    f"{col}",
                    float(X[col].min()),
                    float(X[col].max()),
                    float(X[col].median())
                )
                input_data[col] = val
        submitted = st.form_submit_button("Predict")

    if submitted:
        arr = np.array([list(input_data.values())])
        arr_scaled = scaler.transform(arr)
        pred = model.predict(arr_scaled)[0]

        st.markdown(f"### ✅ Predicted Target Value: {pred:.2f}")

        # Dropout risk
        if pred < 40:
            risk = "Low"
            color = "#28a745"
            percent = int(pred/40*100)
        elif pred < 70:
            risk = "Medium"
            color = "#FFC107"
            percent = int((pred-40)/30*100)
        else:
            risk = "High"
            color = "#DC3545"
            percent = min(int((pred-70)/30*100)+100, 100)

        st.markdown(
            f"""
            <div style='background-color:{color};padding:20px;border-radius:15px;text-align:center;margin:20px 0'>
                <h2 style='color:#000000'>🔥 Dropout Risk: {risk}</h2>
                <progress value="{percent}" max="100"></progress>
            </div>
            """, unsafe_allow_html=True)

# ------------------- Feature Importance -------------------
elif page == "Feature Importance":
    st.title("📊 Feature Importance")
    feat_imp = pd.Series(model.feature_importances_, index=X.columns).sort_values()
    fig, ax = plt.subplots(figsize=(10,6))
    feat_imp.plot(kind='barh', ax=ax, color="#1f77b4")
    ax.set_facecolor('#121212')
    ax.tick_params(colors='white')
    ax.set_title("Feature Importance", color='white')
    st.pyplot(fig)

# ------------------- Data Analysis -------------------
elif page == "Data Analysis":
    st.title("📝 Data Analysis")
    st.subheader("Missing Values")
    st.dataframe(data.isnull().sum(), use_container_width=True)

    st.subheader("Summary Statistics")
    st.dataframe(data.describe(), use_container_width=True)

    st.subheader("Categorical Value Counts")
    for col in categorical_cols:
        st.markdown(f"**{col}**")
        st.dataframe(data[col].value_counts(), use_container_width=True)

