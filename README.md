# Glass-Box vs. Black-Box: Explainable AI for Diabetes Prediction

## Overview

This project explores the difference between interpretable and black-box machine learning models using a diabetes classification task.

It implements a Decision Tree as a glass-box model and a Random Forest as an ensemble black-box model. SHAP (SHapley Additive exPlanations) is used to interpret the Random Forest's predictions at both global and individual levels.

The project also includes an interactive Streamlit application for making predictions and visualizing explanations.

## Objectives

- Build and compare Decision Tree and Random Forest classifiers.
- Evaluate models using standard classification metrics.
- Understand feature importance and model behaviour.
- Apply SHAP to explain individual predictions.
- Develop an interactive prediction application using Streamlit.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- SHAP
- Matplotlib and Seaborn
- Streamlit
- Joblib
- Google Colab

## Dataset

**Pima Indians Diabetes Dataset**

The dataset contains medical measurements used to classify diabetes outcomes.

Target variable:
- 0: Non-diabetic
- 1: Diabetic

Selected zero values in certain medical measurement columns were treated as missing values and imputed using training-set medians.

## Machine Learning Models

### 1. Decision Tree

An interpretable classification model that makes predictions through a sequence of feature-based decision rules.

### 2. Random Forest

An ensemble classification model that combines predictions from multiple decision trees.

## Explainable AI with SHAP

SHAP is used to explain Random Forest predictions.

Implemented visualizations:

- SHAP feature importance bar plot
- SHAP beeswarm summary plot
- SHAP waterfall plot for individual predictions

These explanations illustrate how input features contribute to the model's output.

## Interactive Application

The Streamlit application provides:

- Patient measurement inputs
- Decision Tree predictions
- Random Forest predictions
- Random Forest diabetes-class probability
- Individual SHAP waterfall explanations
- Global feature importance visualization

## Project Structure

```text
Glass-Box-vs-Black-Box-XAI/
│
├── models/
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   └── imputer_medians.pkl
│
├── notebooks/
│   └── Glass_Box_vs_Black_Box_XAI.ipynb
│
├── outputs/
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── shap_summary.png
│   └── shap_waterfall.png
│
├── app.py
├── README.md
├── requirements.txt
└── .gitignore
```

## How to Run Locally

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd Glass-Box-vs-Black-Box-XAI
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run the application

```bash
streamlit run app.py
```

## Limitations

- The dataset is relatively small.
- Model predictions depend on the quality and representativeness of the training data.
- SHAP explanations describe model behaviour, not causal relationships.
- Model probabilities are not clinically validated risk estimates.
- This project is intended for educational purposes and not medical diagnosis.

## Future Improvements

- Hyperparameter optimization
- Cross-validation
- Additional model comparison
- Improved model calibration
- Deployment of the Streamlit application

## Disclaimer

This project is an educational machine learning demonstration. It must not be used as a substitute for professional medical advice or diagnosis.
