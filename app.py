
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt
import os

# ----------------------------------
# 1. PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="Explainable AI - Diabetes Prediction",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Explainable AI: Diabetes Prediction")
st.write(
    "Compare machine learning predictions and understand "
    "why the Random Forest model makes its decisions."
)

st.divider()

# ----------------------------------
# 2. LOAD TRAINED MODELS
# ----------------------------------

@st.cache_resource
def load_models():

    decision_tree = joblib.load(
        "models/decision_tree.pkl"
    )

    random_forest = joblib.load(
        "models/random_forest.pkl"
    )

    medians = joblib.load(
        "models/imputer_medians.pkl"
    )

    explainer = shap.TreeExplainer(random_forest)

    return decision_tree, random_forest, medians, explainer


try:
    dt_model, rf_model, medians, explainer = load_models()
except Exception as e:
    st.error(f"Could not load project files: {e}")
    st.stop()

# ----------------------------------
# 3. USER INPUT
# ----------------------------------

st.header("Patient Information")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        pregnancies = st.number_input(
            "Pregnancies",
            min_value=0,
            max_value=20,
            value=1
        )

        glucose = st.number_input(
            "Glucose",
            min_value=0.0,
            max_value=250.0,
            value=120.0
        )

        blood_pressure = st.number_input(
            "Blood Pressure",
            min_value=0.0,
            max_value=150.0,
            value=70.0
        )

        skin_thickness = st.number_input(
            "Skin Thickness",
            min_value=0.0,
            max_value=100.0,
            value=20.0
        )

    with col2:
        insulin = st.number_input(
            "Insulin",
            min_value=0.0,
            max_value=900.0,
            value=80.0
        )

        bmi = st.number_input(
            "BMI",
            min_value=0.0,
            max_value=80.0,
            value=25.0
        )

        diabetes_pedigree = st.number_input(
            "Diabetes Pedigree Function",
            min_value=0.0,
            max_value=3.0,
            value=0.5
        )

        age = st.number_input(
            "Age",
            min_value=1,
            max_value=120,
            value=30
        )

    submitted = st.form_submit_button(
        "Predict Diabetes Risk",
        use_container_width=True
    )

# ----------------------------------
# 4. PREPROCESS INPUT
# ----------------------------------

if submitted:

    input_data = pd.DataFrame([{
        "Pregnancies": pregnancies,
        "Glucose": glucose,
        "BloodPressure": blood_pressure,
        "SkinThickness": skin_thickness,
        "Insulin": insulin,
        "BMI": bmi,
        "DiabetesPedigreeFunction": diabetes_pedigree,
        "Age": age
    }])

    # Match the feature order used during training
    input_data = input_data[
        list(rf_model.feature_names_in_)
    ]

    # Replace invalid zero measurements
    columns_to_clean = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI"
    ]

    input_data[columns_to_clean] = (
        input_data[columns_to_clean].replace(0, np.nan)
    )

    input_data = input_data.fillna(medians)

    # ----------------------------------
    # 5. MAKE PREDICTIONS
    # ----------------------------------

    dt_prediction = dt_model.predict(input_data)[0]

    rf_prediction = rf_model.predict(input_data)[0]

    probabilities = rf_model.predict_proba(input_data)[0]

    positive_class_index = list(rf_model.classes_).index(1)

    diabetes_probability = probabilities[
        positive_class_index
    ] * 100

    st.divider()
    st.header("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Decision Tree")

        if dt_prediction == 1:
            st.warning("Predicted: Diabetes")
        else:
            st.success("Predicted: No Diabetes")

    with col2:
        st.subheader("Random Forest")

        if rf_prediction == 1:
            st.warning("Predicted: Diabetes")
        else:
            st.success("Predicted: No Diabetes")

        st.metric(
            "Model probability for diabetes",
            f"{diabetes_probability:.2f}%"
        )

    # ----------------------------------
    # 6. SHAP EXPLANATION
    # ----------------------------------

    st.divider()
    st.header("Why did Random Forest make this prediction?")

    shap_values = explainer.shap_values(input_data)

    # Support different SHAP output formats
    if isinstance(shap_values, list):
        values = shap_values[positive_class_index][0]

    elif shap_values.ndim == 3:
        values = shap_values[0, :, positive_class_index]

    else:
        values = shap_values[0]

    base_values = explainer.expected_value

    if isinstance(base_values, (list, np.ndarray)):
        base_value = np.asarray(base_values).reshape(-1)[
            positive_class_index
        ]
    else:
        base_value = base_values

    explanation = shap.Explanation(
        values=values,
        base_values=base_value,
        data=input_data.iloc[0].values,
        feature_names=input_data.columns.tolist()
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    shap.plots.waterfall(
        explanation,
        show=False
    )

    st.pyplot(fig)
    plt.close(fig)

    # ----------------------------------
    # 7. GLOBAL FEATURE IMPORTANCE
    # ----------------------------------

    st.divider()
    st.header("Global Feature Importance")

    importance_path = "outputs/feature_importance.png"

    if os.path.exists(importance_path):
        st.image(
            importance_path,
            use_container_width=True
        )

    st.info(
        "SHAP explanations describe how the model's "
        "prediction is influenced by the input features. "
        "They do not establish medical causation."
    )

    st.caption(
        "Educational demonstration only. "
        "This model is not intended for medical diagnosis."
    )

