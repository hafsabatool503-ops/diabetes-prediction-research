{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Comparative Evaluation of Machine Learning Classifiers for Early Diabetes Prediction\n",
    "**Author:** Hafsa Batool  \n",
    "**Program:** TABSAP AI & ML Internship — Final Research Phase  \n",
    "**Mentor:** Abdullah Khan\n",
    "\n",
    "---\n",
    "### Overview\n",
    "This notebook implements the experimental pipeline for our research paper:\n",
    "1. **Data Loading & Cleaning (Day 5):** Load the Pima Indians Diabetes Dataset, replace invalid physiological zero values with column medians (fit strictly on training data), and standardize features.\n",
    "2. **Model Training (Day 6):** Train three supervised classification models: **Logistic Regression**, **Decision Tree**, and **Random Forest**.\n",
    "3. **Evaluation & Visualization (Day 7):** Compare models using Accuracy, Precision, Recall, and F1-Score, and generate comparison bar charts and feature importance plots."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 1,
   "metadata": {},
   "outputs": [],
   "source": [
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.impute import SimpleImputer\n",
    "from sklearn.preprocessing import StandardScaler\n",
    "from sklearn.linear_model import LogisticRegression\n",
    "from sklearn.tree import DecisionTreeClassifier\n",
    "from sklearn.ensemble import RandomForestClassifier\n",
    "from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report\n",
    "\n",
    "# Set plot style\n",
    "sns.set_theme(style=\"whitegrid\")\n",
    "plt.rcParams[\"figure.dpi\"] = 120"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 1. Load & Inspect the Dataset (Day 5)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 2,
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Dataset Shape: (768, 9)\n",
      "Class Distribution:\n",
      "Outcome\n",
      "0    500\n",
      "1    268\n",
      "Name: count, dtype: int64\n"
     ]
    }
   ],
   "source": [
    "# Load Pima Indians Diabetes Dataset from public repository\n",
    "url = \"https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv\"\n",
    "columns = [\n",
    "    \"Pregnancies\", \"Glucose\", \"BloodPressure\", \"SkinThickness\",\n",
    "    \"Insulin\", \"BMI\", \"DiabetesPedigreeFunction\", \"Age\", \"Outcome\"\n",
    "]\n",
    "\n",
    "df = pd.read_csv(url, names=columns)\n",
    "print(\"Dataset Shape:\", df.shape)\n",
    "print(\"Class Distribution:\\n\", df[\"Outcome\"].value_counts())\n",
    "df.head()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Data Cleaning & Train-Test Split\n",
    "Physiological features (`Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`) cannot biologically be `0`. We convert those zeros to `NaN`, split the dataset (80% train / 20% test stratified), and apply median imputation + feature scaling fit only on the training set."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 3,
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "Invalid zero counts before cleaning:\n",
      "Glucose            5\n",
      "BloodPressure     35\n",
      "SkinThickness    227\n",
      "Insulin          374\n",
      "BMI               11\n",
      "dtype: int64\n",
      "\n",
      "Training samples: 614 | Test samples: 154\n"
     ]
    }
   ],
   "source": [
    "zero_invalid_cols = [\"Glucose\", \"BloodPressure\", \"SkinThickness\", \"Insulin\", \"BMI\"]\n",
    "print(\"Invalid zero counts before cleaning:\")\n",
    "print((df[zero_invalid_cols] == 0).sum())\n",
    "\n",
    "# Replace 0 with NaN in physiological columns\n",
    "df[zero_invalid_cols] = df[zero_invalid_cols].replace(0, np.nan)\n",
    "\n",
    "X = df.drop(\"Outcome\", axis=1)\n",
    "y = df[\"Outcome\"]\n",
    "\n",
    "# Stratified 80/20 split\n",
    "X_train, X_test, y_train, y_test = train_test_split(\n",
    "    X, y, test_size=0.20, random_state=42, stratify=y\n",
    ")\n",
    "\n",
    "# Median imputation fit on training set only\n",
    "imputer = SimpleImputer(strategy=\"median\")\n",
    "X_train_imp = imputer.fit_transform(X_train)\n",
    "X_test_imp = imputer.transform(X_test)\n",
    "\n",
    "# Feature standardization\n",
    "scaler = StandardScaler()\n",
    "X_train_scaled = scaler.fit_transform(X_train_imp)\n",
    "X_test_scaled = scaler.transform(X_test_imp)\n",
    "\n",
    "print(f\"\\nTraining samples: {X_train_scaled.shape[0]} | Test samples: {X_test_scaled.shape[0]}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Train & Compare Machine Learning Models (Day 6 & Day 7)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 4,
   "metadata": {},
   "outputs": [
    {
     "name": "stdout",
     "output_type": "stream",
     "text": [
      "=== Model Comparison Table ===\n",
      "                 Model  Accuracy (%)  Precision  Recall  F1-Score\n",
      "0  Logistic Regression         70.78     0.6000  0.5000    0.5455\n",
      "1        Decision Tree         75.97     0.6545  0.6667    0.6606\n",
      "2        Random Forest         77.92     0.7174  0.6111    0.6600\n"
     ]
    }
   ],
   "source": [
    "models = {\n",
    "    \"Logistic Regression\": LogisticRegression(random_state=42, max_iter=1000),\n",
    "    \"Decision Tree\": DecisionTreeClassifier(max_depth=5, random_state=42),\n",
    "    \"Random Forest\": RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)\n",
    "}\n",
    "\n",
    "results = []\n",
    "for name, model in models.items():\n",
    "    model.fit(X_train_scaled, y_train)\n",
    "    y_pred = model.predict(X_test_scaled)\n",
    "    \n",
    "    results.append({\n",
    "        \"Model\": name,\n",
    "        \"Accuracy (%)\": round(accuracy_score(y_test, y_pred) * 100, 2),\n",
    "        \"Precision\": round(precision_score(y_test, y_pred), 4),\n",
    "        \"Recall\": round(recall_score(y_test, y_pred), 4),\n",
    "        \"F1-Score\": round(f1_score(y_test, y_pred), 4)\n",
    "    })\n",
    "\n",
    "results_df = pd.DataFrame(results)\n",
    "print(\"=== Model Comparison Table ===\")\n",
    "print(results_df.to_string(index=False))"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Visual Comparison Charts (Day 7)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 5,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Chart 1: Model Performance Comparison\n",
    "plot_df = results_df.copy()\n",
    "plot_df[\"Accuracy\"] = plot_df[\"Accuracy (%)\"] / 100.0\n",
    "melted = plot_df.melt(\n",
    "    id_vars=\"Model\",\n",
    "    value_vars=[\"Accuracy\", \"Precision\", \"Recall\", \"F1-Score\"],\n",
    "    var_name=\"Metric\",\n",
    "    value_name=\"Score\"\n",
    ")\n",
    "\n",
    "plt.figure(figsize=(8, 4.5))\n",
    "sns.barplot(data=melted, x=\"Metric\", y=\"Score\", hue=\"Model\", palette=[\"#94a3b8\", \"#3b82f6\", \"#0f4c81\"])\n",
    "plt.title(\"Model Performance Comparison on Pima Indians Diabetes Dataset\", fontsize=12, fontweight=\"bold\")\n",
    "plt.ylim(0, 1.0)\n",
    "plt.ylabel(\"Score (0.0 - 1.0)\")\n",
    "plt.legend(title=\"Classifier\")\n",
    "plt.tight_layout()\n",
    "plt.show()\n",
    "\n",
    "# Chart 2: Feature Importance from Random Forest\n",
    "rf_model = models[\"Random Forest\"]\n",
    "importances = pd.Series(rf_model.feature_importances_, index=X.columns).sort_values(ascending=True)\n",
    "\n",
    "plt.figure(figsize=(8, 4))\n",
    "importances.plot(kind=\"barh\", color=\"#0f4c81\")\n",
    "plt.title(\"Feature Importance (Random Forest Classifier)\", fontsize=12, fontweight=\"bold\")\n",
    "plt.xlabel(\"Relative Importance\")\n",
    "plt.tight_layout()\n",
    "plt.show()"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "name": "python",
   "version": "3.10.12"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}