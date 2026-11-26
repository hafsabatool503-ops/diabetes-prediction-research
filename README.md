# Early Diabetes Prediction Using Machine Learning

[![Python](https://img.shields.io/badge/Python-3.x-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-ML-orange.svg)](https://scikit-learn.org/)
[![Status](https://img.shields.io/badge/Status-Completed-success.svg)]()

A 10-day research internship project focused on early diabetes prediction using supervised machine learning classification models on clinical tabular data.

## Project Overview
Early identification of diabetes supports timely clinical screening and preventive care. This repository presents a comparative evaluation of three supervised classification algorithms trained and tested on the clinical dataset (768 records, 8 diagnostic features, and binary target `Outcome`):

- **Logistic Regression**
- **Decision Tree**
- **Random Forest**

## Methodology & Data Pipeline
- **Data Cleaning:** Biologically invalid zero values across physiological attributes (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, and `BMI`) were converted to missing values and imputed using column medians fitted strictly on the training set to prevent data leakage.
- **Train / Test Split:** Stratified 80/20 split (`614` training samples and `154` testing samples) to maintain balanced class proportions across sets.
- **Feature Standardization:** Applied `StandardScaler` fitted on the training data prior to model training and evaluation.
- **Model Evaluation:** Assessed models using **Accuracy**, **Precision**, **Recall**, and **F1-Score**, along with visual performance and feature importance comparisons.

## Experimental Results

| Model | Accuracy (%) | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | **77.92%** | **0.7174** | 0.6111 | 0.6600 |
| **Decision Tree** | 75.97% | 0.6545 | **0.6667** | **0.6606** |
| **Logistic Regression** | 70.78% | 0.6000 | 0.5000 | 0.5455 |

### Key Takeaways
- **Highest Accuracy:** **Random Forest** achieved the strongest overall test accuracy at **77.92%** with the highest precision (**0.7174**).
- **Best F1-Score & Recall:** **Decision Tree** achieved the highest F1-score (**0.6606**) and recall (**0.6667**), making it competitive for identifying positive cases.

## Repository Structure
- `diabetes_prediction_jupyter_notebook.ipynb` — End-to-end experimental notebook covering preprocessing, model training, evaluation metrics, and visualization charts.
- `README.md` — Project documentation, methodology summary, and experimental results.
- *(Add `diabetes_dataset.csv` and your final Research Paper PDF here if uploaded to the repository.)*

## Limitations & Future Work
- Perform hyperparameter tuning and k-fold cross-validation to further stabilize performance across splits.
- Explore decision threshold optimization to improve clinical recall without excessive false positives.
- Validate findings on larger and more diverse clinical datasets.

## Author & Mentorship
- **Author:** Hafsa Batool
- **Program:** TABSAP AI & ML Internship — Final Research Phase
- **Mentor:** Abdullah Khan
