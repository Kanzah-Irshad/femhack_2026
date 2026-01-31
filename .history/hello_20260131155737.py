import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

st.set_page_config(page_title="Student Dropout Dashboard", layout="wide", initial_sidebar_state="expanded")

# ---------------- Enhanced Dark Theme CSS ----------------
st.markdown("""
<style>
/* Import Google Fonts */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* Global Styles */
* {
    font-family: 'Inter', sans-serif;
}

/* App Background */
.stApp {
    background: linear-gradient(135deg, #0f0f1e 0%, #1a1a2e 100%);
    color: #E8E8E8;
}

/* Main Content Area */
.main .block-container {
    padding: 2rem 3rem;
    max-width: 1400px;
}

/* Sidebar Styling */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #16213e 0%, #0f3460 100%);
    border-right: 1px solid #533483;
}

[data-testid="stSidebar"] > div:first-child {
    background: transparent;
}

/* Sidebar Text */
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stMarkdown {
    color: #FFFFFF !important;
    font-weight: 500;
}

/* Sidebar Title */
[data-testid="stSidebar"] h1 {
    font-size: 1.8rem;
    font-weight: 700;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 2rem;
}

/* Radio Buttons */
[data-testid="stSidebar"] .stRadio > label {
    color: #FFFFFF !important;
    font-size: 1.1rem;
    font-weight: 600;
    margin-bottom: 1rem;
}

[data-testid="stSidebar"] .stRadio > div {
    background: rgba(255, 255, 255, 0.05);
    border-radius: 12px;
    padding: 1rem;
}

[data-testid="stSidebar"] .stRadio label {
    color: #E8E8E8 !important;
    padding: 0.8rem 1rem;
    border-radius: 8px;
    transition: all 0.3s ease;
}

[data-testid="stSidebar"] .stRadio label:hover {
    background: rgba(102, 126, 234, 0.2);
}

/* Input Fields in Sidebar */
[data-testid="stSidebar"] input,
[data-testid="stSidebar"] select,
[data-testid="stSidebar"] textarea,
[data-testid="stSidebar"] .stSelectbox,
[data-testid="stSidebar"] .stNumberInput {
    background-color: rgba(255, 255, 255, 0.1) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(102, 126, 234, 0.3) !important;
    border-radius: 8px !important;
    padding: 0.5rem !important;
}

[data-testid="stSidebar"] input::placeholder {
    color: rgba(255, 255, 255, 0.5) !important;
}

/* Form Styling */
[data-testid="stSidebar"] .stForm {
    background: rgba(255, 255, 255, 0.03);
    border-radius: 12px;
    padding: 1.5rem;
    border: 1px solid rgba(102, 126, 234, 0.2);
}

/* Submit Button in Sidebar */
[data-testid="stSidebar"] .stButton > button {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.75rem 2rem;
    font-weight: 600;
    font-size: 1rem;
    width: 100%;
    transition: all 0.3s ease;
    box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
}

[data-testid="stSidebar"] .stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 20px rgba(102, 126, 234, 0.6);
}

/* Main Title */
h1 {
    color: #FFFFFF !important;
    font-weight: 700;
    font-size: 2.5rem;
    margin-bottom: 2rem;
    text-shadow: 0 2px 10px rgba(102, 126, 234, 0.3);
}

/* Subtitles */
h2, h3 {
    color: #E8E8E8 !important;
    font-weight: 600;
    margin-top: 2rem;
    margin-bottom: 1rem;
}

/* Metric Cards */
[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-size: 2rem !important;
    font-weight: 700 !important;
}

[data-testid="stMetricLabel"] {
    color: #B8B8B8 !important;
    font-weight: 500 !important;
}

/* Custom Metric Container */
.metric-card {
    background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%);
    border: 1px solid rgba(102, 126, 234, 0.3);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    transition: all 0.3s ease;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
}

.metric-card:hover {
    transform: translateY(-5px);
    box-shadow: 0 8px 25px rgba(102, 126, 234, 0.3);
    border-color: rgba(102, 126, 234, 0.6);
}

.metric-card h4 {
    color: #B8B8B8 !important;
    font-size: 0.9rem;
    font-weight: 500;
    margin-bottom: 0.5rem;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.metric-card h2 {
    color: #FFFFFF !important;
    font-size: 2.5rem;
    font-weight: 700;
    margin: 0;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* DataFrames */
[data-testid="stDataFrame"] {
    background: rgba(255, 255, 255, 0.05);
    border-radius: 12px;
    border: 1px solid rgba(102, 126, 234, 0.2);
}

[data-testid="stDataFrame"] table {
    color: #E8E8E8 !important;
}

[data-testid="stDataFrame"] th {
    background: rgba(102, 126, 234, 0.2) !important;
    color: #FFFFFF !important;
    font-weight: 600;
    padding: 1rem !important;
}

[data-testid="stDataFrame"] td {
    background: rgba(255, 255, 255, 0.03) !important;
    color: #E8E8E8 !important;
    padding: 0.8rem !important;
    border-bottom: 1px solid rgba(255, 255, 255, 0.05) !important;
}

/* Risk Card */
.risk-card {
    border-radius: 20px;
    padding: 2.5rem;
    text-align: center;
    margin: 2rem 0;
    box-shadow: 0 10px 40px rgba(0, 0, 0, 0.3);
    border: 2px solid;
}

.risk-card h2 {
    font-size: 2rem;
    font-weight: 700;
    margin: 1rem 0;
    text-shadow: 0 2px 10px rgba(0, 0, 0, 0.3);
}

.risk-card h3 {
    font-size: 1.2rem;
    margin-bottom: 1rem;
    opacity: 0.9;
}

/* Progress Bar */
.progress-container {
    width: 100%;
    background: rgba(0, 0, 0, 0.3);
    border-radius: 50px;
    height: 30px;
    overflow: hidden;
    margin-top: 1.5rem;
    box-shadow: inset 0 2px 10px rgba(0, 0, 0, 0.3);
}

.progress-bar {
    height: 100%;
    border-radius: 50px;
    transition: width 0.6s ease;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 600;
    font-size: 0.9rem;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.3);
}

/* Prediction Result */
.prediction-result {
    background: linear-gradient(135deg, rgba(102, 126, 234, 0.2) 0%, rgba(118, 75, 162, 0.2) 100%);
    border: 2px solid rgba(102, 126, 234, 0.5);
    border-radius: 20px;
    padding: 2rem;
    margin: 2rem 0;
    text-align: center;
}

.prediction-result h3 {
    color: #FFFFFF !important;
    font-size: 1.5rem;
    margin-bottom: 1rem;
}

.prediction-value {
    font-size: 3rem;
    font-weight: 700;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

/* Section Headers */
.section-header {
    background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%);
    border-left: 4px solid #667eea;
    padding: 1rem 1.5rem;
    border-radius: 8px;
    margin: 2rem 0 1rem 0;
}

.section-header h2 {
    color: #FFFFFF !important;
    margin: 0 !important;
    font-size: 1.5rem;
}

/* Info Box */
.info-box {
    background: rgba(102, 126, 234, 0.1);
    border: 1px solid rgba(102, 126, 234, 0.3);
    border-radius: 12px;
    padding: 1.5rem;
    margin: 1rem 0;
    color: #E8E8E8;
}

.info-box p {
    margin: 0;
    line-height: 1.6;
}

/* Scrollbar */
::-webkit-scrollbar {
    width: 10px;
    height: 10px;
}

::-webkit-scrollbar-track {
    background: rgba(255, 255, 255, 0.05);
}

::-webkit-scrollbar-thumb {
    background: rgba(102, 126, 234, 0.5);
    border-radius: 10px;
}

::-webkit-scrollbar-thumb:hover {
    background: rgba(102, 126, 234, 0.7);
}

/* All text elements */
p, span, div, label {
    color: #E8E8E8 !important;
}

/* Expander */
.streamlit-expanderHeader {
    background: rgba(102, 126, 234, 0.1);
    border-radius: 8px;
    color: #FFFFFF !important;
}

.streamlit-expanderContent {
    background: rgba(255, 255, 255, 0.03);
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- Sidebar ----------------
with st.sidebar:
    st.markdown("# 🎓 Student Dropout Analytics")
    st.markdown("---")
    st.markdown("### 📊 Navigation")
    page = st.radio(
        "",
        ["📈 Dashboard", "🔮 Prediction", "🎯 Feature Importance", "📝 Data Analysis"],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("""
    <div style='background: rgba(102, 126, 234, 0.1); padding: 1rem; border-radius: 10px; margin-top: 2rem;'>
        <p style='margin: 0; font-size: 0.85rem; line-height: 1.6;'>
            💡 <b>Tip:</b> This dashboard helps identify students at risk of dropout using machine learning predictions.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ---------------- Load dataset ----------------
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

# ---------------- Dashboard ----------------
if page == "📈 Dashboard":
    st.markdown("# 🎓 Student Dropout Analytics Dashboard")
    st.markdown("### Model Performance Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class='metric-card'>
            <h4>Mean Squared Error</h4>
            <h2>{mse:.2f}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class='metric-card'>
            <h4>R² Score</h4>
            <h2>{r2:.3f}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class='metric-card'>
            <h4>Total Students</h4>
            <h2>{len(data):,}</h2>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        accuracy_pct = max(0, min(100, r2 * 100))
        st.markdown(f"""
        <div class='metric-card'>
            <h4>Accuracy</h4>
            <h2>{accuracy_pct:.1f}%</h2>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("<div class='section-header'><h2>📋 Dataset Preview</h2></div>", unsafe_allow_html=True)
    st.dataframe(data.head(10), use_container_width=True, height=400)
    
    st.markdown("<div class='section-header'><h2>🔥 Correlation Heatmap</h2></div>", unsafe_allow_html=True)
    
    fig, ax = plt.subplots(figsize=(14, 10))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#1a1a2e')
    
    sns.heatmap(data.corr(), annot=True, cmap='coolwarm', ax=ax, 
                cbar_kws={'label': 'Correlation'}, fmt='.2f',
                linewidths=0.5, linecolor='#0f0f1e')
    
    ax.set_title('Feature Correlation Matrix', color='white', fontsize=16, pad=20, fontweight='bold')
    ax.tick_params(colors='white', labelsize=9)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(colors='white')
    cbar.ax.yaxis.label.set_color('white')
    
    st.pyplot(fig, use_container_width=True)
    plt.close()

# ---------------- Prediction ----------------
elif page == "🔮 Prediction":
    st.markdown("# 🔮 Student Dropout Risk Prediction")
    
    st.markdown("""
    <div class='info-box'>
        <p><b>📌 Instructions:</b> Fill in the student information in the sidebar form and click 'Predict' to assess dropout risk.</p>
    </div>
    """, unsafe_allow_html=True)
    
    input_data = {}
    
    with st.sidebar:
        with st.form("input_form"):
            st.markdown("### 📝 Student Information")
            
            for i, col in enumerate(X.columns):
                if col in categorical_cols:
                    options = list(le_dict[col].classes_)
                    val = st.selectbox(f"**{col.replace('_', ' ').title()}**", options, key=f"cat_{i}")
                    input_data[col] = le_dict[col].transform([val])[0]
                else:
                    val = st.number_input(
                        f"**{col.replace('_', ' ').title()}**", 
                        float(X[col].min()), 
                        float(X[col].max()), 
                        float(X[col].median()),
                        key=f"num_{i}"
                    )
                    input_data[col] = val
            
            submitted = st.form_submit_button("🚀 Predict Risk", use_container_width=True)
    
    if submitted:
        arr = np.array([list(input_data.values())])
        arr_scaled = scaler.transform(arr)
        pred = model.predict(arr_scaled)[0]
        
        st.markdown(f"""
        <div class='prediction-result'>
            <h3>📊 Predicted Target Value</h3>
            <div class='prediction-value'>{pred:.2f}</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Determine risk level
        if pred < 40:
            risk = "Low Risk"
            color = "#28a745"
            bg_color = "rgba(40, 167, 69, 0.2)"
            border_color = "#28a745"
            emoji = "✅"
            percent = int(pred / 40 * 100)
            message = "Student shows strong engagement and low dropout risk."
        elif pred < 70:
            risk = "Medium Risk"
            color = "#FFC107"
            bg_color = "rgba(255, 193, 7, 0.2)"
            border_color = "#FFC107"
            emoji = "⚠️"
            percent = int(((pred - 40) / 30) * 100)
            message = "Student requires monitoring and support intervention."
        else:
            risk = "High Risk"
            color = "#DC3545"
            bg_color = "rgba(220, 53, 69, 0.2)"
            border_color = "#DC3545"
            emoji = "🔴"
            percent = min(int(((pred - 70) / 30) * 100), 100)
            message = "Student at critical risk - immediate intervention needed."
        
        st.markdown(f"""
        <div class='risk-card' style='background: {bg_color}; border-color: {border_color};'>
            <h3 style='color: {color};'>Risk Assessment</h3>
            <h2 style='color: {color};'>{emoji} {risk}</h2>
            <p style='color: #E8E8E8; font-size: 1.1rem; margin: 1rem 0;'>{message}</p>
            <div class='progress-container'>
                <div class='progress-bar' style='width: {percent}%; background: {color};'>
                    {percent}%
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Additional insights
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"""
            <div class='metric-card'>
                <h4>Risk Score</h4>
                <h2>{pred:.1f}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            confidence = r2 * 100
            st.markdown(f"""
            <div class='metric-card'>
                <h4>Model Confidence</h4>
                <h2>{confidence:.1f}%</h2>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown(f"""
            <div class='metric-card'>
                <h4>Risk Level</h4>
                <h2 style='color: {color} !important;'>{risk.split()[0]}</h2>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div style='text-align: center; padding: 4rem 2rem; background: rgba(102, 126, 234, 0.05); border-radius: 20px; border: 2px dashed rgba(102, 126, 234, 0.3);'>
            <h2 style='color: #667eea;'>👈 Fill the form to start prediction</h2>
            <p style='color: #B8B8B8; font-size: 1.1rem; margin-top: 1rem;'>
                Enter student information in the sidebar and click 'Predict Risk'
            </p>
        </div>
        """, unsafe_allow_html=True)

# ---------------- Feature Importance ----------------
elif page == "🎯 Feature Importance":
    st.markdown("# 🎯 Feature Importance Analysis")
    
    st.markdown("""
    <div class='info-box'>
        <p><b>📊 About:</b> This chart shows which features have the most impact on predicting student dropout risk. Higher values indicate stronger influence.</p>
    </div>
    """, unsafe_allow_html=True)
    
    feat_imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=True)
    
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#1a1a2e')
    
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(feat_imp)))
    bars = ax.barh(range(len(feat_imp)), feat_imp.values, color=colors, edgecolor='white', linewidth=0.5)
    
    ax.set_yticks(range(len(feat_imp)))
    ax.set_yticklabels([col.replace('_', ' ').title() for col in feat_imp.index], color='white', fontsize=10)
    ax.set_xlabel('Importance Score', color='white', fontsize=12, fontweight='bold')
    ax.set_title('Feature Importance Ranking', color='white', fontsize=16, pad=20, fontweight='bold')
    ax.tick_params(colors='white', labelsize=10)
    ax.grid(axis='x', alpha=0.2, color='white', linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_color('white')
    ax.spines['left'].set_color('white')
    
    # Add value labels on bars
    for i, (bar, value) in enumerate(zip(bars, feat_imp.values)):
        ax.text(value, i, f' {value:.4f}', va='center', color='white', fontsize=9, fontweight='bold')
    
    st.pyplot(fig, use_container_width=True)
    plt.close()
    
    st.markdown("<div class='section-header'><h2>📋 Feature Importance Table</h2></div>", unsafe_allow_html=True)
    
    feat_df = pd.DataFrame({
        'Feature': [col.replace('_', ' ').title() for col in feat_imp.sort_values(ascending=False).index],
        'Importance': feat_imp.sort_values(ascending=False).values,
        'Percentage': (feat_imp.sort_values(ascending=False).values / feat_imp.sum() * 100)
    })
    feat_df['Rank'] = range(1, len(feat_df) + 1)
    feat_df = feat_df[['Rank', 'Feature', 'Importance', 'Percentage']]
    feat_df['Importance'] = feat_df['Importance'].apply(lambda x: f"{x:.4f}")
    feat_df['Percentage'] = feat_df['Percentage'].apply(lambda x: f"{x:.2f}%")
    
    st.dataframe(feat_df, use_container_width=True, height=400)

# ---------------- Data Analysis ----------------
elif page == "📝 Data Analysis":
    st.markdown("# 📝 Data Analysis & Statistics")
    
    tab1, tab2, tab3 = st.tabs(["📊 Summary Statistics", "🔍 Missing Values", "📈 Distributions"])
    
    with tab1:
        st.markdown("<div class='section-header'><h2>📊 Summary Statistics</h2></div>", unsafe_allow_html=True)
        st.dataframe(data.describe(), use_container_width=True, height=400)
        
        st.markdown("<div class='section-header'><h2>📋 Data Info</h2></div>", unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown(f"""
            <div class='metric-card'>
                <h4>Total Rows</h4>
                <h2>{len(data):,}</h2>
            </div>
            """, unsafe_allow_html=True)
        with col2:
            st.markdown(f"""
            <div class='metric-card'>
                <h4>Total Columns</h4>
                <h2>{len(data.columns)}</h2>
            </div>
            """, unsafe_allow_html=True)
        with col3:
            st.markdown(f"""
            <div class='metric-card'>
                <h4>Memory Usage</h4>
                <h2>{data.memory_usage(deep=True).sum() / 1024:.1f} KB</h2>
            </div>
            """, unsafe_allow_html=True)
    
    with tab2:
        st.markdown("<div class='section-header'><h2>🔍 Missing Values Analysis</h2></div>", unsafe_allow_html=True)
        
        missing_df = pd.DataFrame({
            'Column': data.columns,
            'Missing Count': data.isnull().sum().values,
            'Missing Percentage': (data.isnull().sum().values / len(data) * 100)
        })
        missing_df = missing_df[missing_df['Missing Count'] > 0]
        
        if len(missing_df) > 0:
            st.dataframe(missing_df, use_container_width=True)
        else:
            st.markdown("""
            <div style='text-align: center; padding: 3rem; background: rgba(40, 167, 69, 0.1); border-radius: 15px; border: 2px solid rgba(40, 167, 69, 0.3);'>
                <h2 style='color: #28a745;'>✅ No Missing Values</h2>
                <p style='color: #B8B8B8; font-size: 1.1rem;'>All data is complete and ready for analysis!</p>
            </div>
            """, unsafe_allow_html=True)
    
    with tab3:
        st.markdown("<div class='section-header'><h2>📈 Categorical Value Distributions</h2></div>", unsafe_allow_html=True)
        
        original_data = pd.read_csv('./data/xAPI-Edu-Data.csv')
        cat_cols_original = original_data.select_dtypes(include='object').columns
        
        for col in cat_cols_original:
            with st.expander(f"📊 {col.replace('_', ' ').title()}", expanded=False):
                value_counts = original_data[col].value_counts()
                
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    fig, ax = plt.subplots(figsize=(10, 6))
                    fig.patch.set_facecolor('#1a1a2e')
                    ax.set_facecolor('#1a1a2e')
                    
                    colors = plt.cm.Set3(np.linspace(0, 1, len(value_counts)))
                    bars = ax.bar(range(len(value_counts)), value_counts.values, color=colors, 
                                 edgecolor='white', linewidth=1.5)
                    
                    ax.set_xticks(range(len(value_counts)))
                    ax.set_xticklabels(value_counts.index, rotation=45, ha='right', color='white')
                    ax.set_ylabel('Count', color='white', fontweight='bold')
                    ax.set_title(f'{col.replace("_", " ").title()} Distribution', 
                               color='white', fontsize=14, fontweight='bold', pad=15)
                    ax.tick_params(colors='white')
                    ax.grid(axis='y', alpha=0.2, color='white', linestyle='--')
                    ax.spines['top'].set_visible(False)
                    ax.spines['right'].set_visible(False)
                    ax.spines['bottom'].set_color('white')
                    ax.spines['left'].set_color('white')
                    
                    for bar in bars:
                        height = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2., height,
                               f'{int(height)}', ha='center', va='bottom', color='white', 
                               fontweight='bold', fontsize=9)
                    
                    st.pyplot(fig, use_container_width=True)
                    plt.close()
                
                with col2:
                    df_display = pd.DataFrame({
                        'Category': value_counts.index,
                        'Count': value_counts.values,
                        'Percentage': (value_counts.values / len(original_data) * 100).round(2)
                    })
                    df_display['Percentage'] = df_display['Percentage'].apply(lambda x: f"{x}%")
                    st.dataframe(df_display, use_container_width=True, height=300)