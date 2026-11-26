# Early Diabetes Prediction Using Machine Learning

A 10-day research internship project focused on early diabetes prediction from clinical tabular data using supervised machine learning classification models.

## Overview
Early identification of diabetes supports timely clinical intervention and risk management. This repository presents a comparative study of three classification algorithms on a 768-record clinical dataset containing 8 diagnostic features and a binary outcome variable (`Outcome`):
- **Logistic Regression**
- **Decision Tree**
- **Random Forest**

## Methodology & Preprocessing
- **Data Cleaning:** Invalid zero values in physiological attributes (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI`) were treated using median imputation fitted strictly on the training set to prevent data leakage.
- **Train / Test Split:** Stratified split separating training and testing sets for balanced class evaluation.
- **Feature Scaling:** Standardized features for Logistic Regression.
- **Evaluation Metrics:** Accuracy, Precision, Recall, and F1-Score.

## Model Performance Summary

| Model | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **82.47%** | **80.49%** | **63.46%** | **70.97%** |
| Decision Tree | 80.52% | 75.00% | 63.46% | 68.75% |
| Random Forest | 79.87% | 76.92% | 57.69% | 65.93% |

**Key Finding:** **Logistic Regression** achieved the strongest overall performance on the test split with **82.47% accuracy** and a **70.97% F1-score**.

## Repository Contents
- `diabetes_prediction_jupyter_notebook.ipynb` *(or `.md`)* — Complete experimental workflow covering preprocessing, model training, evaluation metrics, and visualization code.
- `diabetes_dataset.csv` — Clinical dataset used for training and testing.
- `Diabetes_Prediction_Research_Paper_Final.pdf` — Final research paper documenting literature review, methodology, experimental results, and conclusions.
- `README.md` — Project overview and documentation.

## Future Work
- Hyperparameter tuning and k-fold cross-validation across models
- Exploring additional clinical datasets and feature engineering strategies
- Threshold tuning to further optimize recall for early screening

## Author
**Hafsa Batool**  
10-Day AI & ML Research Internship Project — Early Diabetes Prediction
