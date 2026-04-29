# Telco Customer Churn Prediction 📡

This repository contains a Machine Learning project to predict customer churn using the Telco dataset.

## 📋 Task Overview
- **Data Prep:** Handling missing values and encoding features.
- **Algorithms:** Logistic Regression, KNN, Decision Tree, and Random Forest.
- **Evaluation:** Focused on Recall and ROC-AUC scores.

## 🛠 Usage
1. Clone this repo.
2. Install dependencies: `pip install -r requirements.txt`
3. Add `Telco-Customer-Churn.csv` to the root folder.
4. Run `python main.py`

## 💡 Insights
Based on the analysis, **Random Forest** provided the best balance between Precision and Recall. Tenure and Contract type are the most significant features influencing churn.