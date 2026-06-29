import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# 1. Page Configuration
st.set_page_config(page_title="Cardio-Risk AI", layout="centered")
st.title("🫀 Cardiovascular Risk Diagnostic System")
st.markdown("Professional-grade AI clinical decision support tool.")

# 2. Optimized Pipeline Loading (Cached for Efficiency)
@st.cache_resource
def get_trained_model():
    dataset = pd.read_csv("heart.csv").drop(columns=['id', 'dataset'], errors='ignore')
    dataset['target'] = (dataset['num'] > 0).astype(int)
    X = dataset.drop(columns=['num', 'target'])
    y = dataset['target']
    
    preprocessor = ColumnTransformer([
        ('num', Pipeline([('imp', SimpleImputer(strategy='median')), ('scl', StandardScaler())]), 
         ['age', 'trestbps', 'chol', 'thalch', 'oldpeak', 'ca']),
        ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(handle_unknown='ignore'))]), 
         ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal'])
    ])
    
    model = Pipeline([('pre', preprocessor), ('clf', RandomForestClassifier(n_jobs=-1))])
    model.fit(X, y)
    return model, X.columns

model, features = get_trained_model()

# 3. Professional UI Input Fields
st.sidebar.header("Patient Vitals")
age = st.sidebar.number_input("Age", 20, 100, 50)
sex = st.sidebar.selectbox("Sex", ["Male", "Female"])
cp = st.sidebar.selectbox("Chest Pain Type", ["typical angina", "atypical angina", "non-anginal", "asymptomatic"])
trestbps = st.sidebar.number_input("Resting Blood Pressure", 80, 250, 120)
chol = st.sidebar.number_input("Cholesterol", 100, 600, 200)
fbs = st.sidebar.selectbox("FBS > 120", ["TRUE", "FALSE"])
restecg = st.sidebar.selectbox("ECG", ["normal", "lv hypertrophy", "st-t abnormality"])
thalch = st.sidebar.number_input("Max Heart Rate", 60, 220, 150)
exang = st.sidebar.selectbox("Exercise Angina", ["TRUE", "FALSE"])
oldpeak = st.sidebar.number_input("Oldpeak", 0.0, 10.0, 1.0)
slope = st.sidebar.selectbox("Slope", ["upsloping", "flat", "downsloping"])
ca = st.sidebar.number_input("Major Vessels", 0, 3, 0)
thal = st.sidebar.selectbox("Thalassemia", ["normal", "fixed defect", "reversable defect"])

# 4. Prediction Execution
if st.button("Generate Diagnostic Report"):
    input_data = pd.DataFrame([[age, sex, cp, trestbps, chol, fbs, restecg, thalch, exang, oldpeak, slope, ca, thal]], 
                              columns=features)
    
    prob = model.predict_proba(input_data)[0][1] * 100
    
    # Visual Output
    st.metric("Risk Probability", f"{prob:.1f}%")
    
    if prob > 70:
        st.error("🚨 CRITICAL: HIGH RISK. Consult a Cardiologist IMMEDIATELY.")
    elif prob > 40:
        st.warning("⚠️ WARNING: ELEVATED RISK. Schedule a medical checkup soon.")
    else:
        st.success("✅ STATUS: LOW RISK. Maintain healthy lifestyle; no immediate consultation required.")
