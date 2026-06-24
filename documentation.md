# Project Documentation: Breast Cancer Diagnostic System

## 1. Introduction
The Breast Cancer Diagnostic System is a machine learning project designed to predict whether a breast mass is **Benign** or **Malignant** based on features computed from a digitized image of a fine needle aspirate (FNA) of a breast mass.

This project is developed as part of a 6-week internship program at CodTech IT Solutions.
* **Intern ID:** CTTS057
* **Full Name:** Santhosh Kumar.S

## 2. Dataset
The dataset utilized is the **Breast Cancer Wisconsin (Diagnostic) Dataset**, which is available directly through `sklearn.datasets.load_breast_cancer()`. It contains 569 instances, each with 30 numeric, predictive features and a target variable (0 = Malignant, 1 = Benign).

## 3. Methodology

### 3.1 Exploratory Data Analysis (EDA)
EDA is performed to understand the distribution and relationships of features. Key visualizations include:
- Target class distribution (Countplot)
- Correlation heatmap of features
- Feature distributions for mean radius, mean texture, mean perimeter, and mean area
- Feature importance is calculated using a preliminary Random Forest model to determine the Top 5 most important features.

  ![Feature Importance](screenshots/feature_importance.png)

- A pairplot is generated based on the top 5 important features to observe multidimensional relationships.

### 3.2 Data Preprocessing
- **Missing Values:** Checked implicitly (the Sklearn dataset is clean, but the pipeline verifies).
- **Scaling:** Due to varying magnitudes of features (e.g., area vs. smoothness), `StandardScaler` is applied to scale the features to mean 0 and variance 1. The scaler is saved for inference.
- **Data Splitting:** The data is split into 80% training and 20% testing sets.

### 3.3 Model Training
Four classifiers are trained and evaluated:
1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier
4. Support Vector Machine (SVM)

### 3.4 Evaluation and Selection
Models are evaluated on the test set using standard classification metrics:
- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score

**Model Comparison:**
![Model Comparison](screenshots/model_comparison.png)

**Confusion Matrix (Best Model):**
![Confusion Matrix](screenshots/confusion_matrix.png)

**ROC Curve:**
![ROC Curve](screenshots/roc_curve.png)

**Selection Criteria:**
In the context of medical diagnosis, False Negatives (predicting benign when it's malignant) are highly detrimental. Therefore, **F1-Score** is used as the primary selection metric. If F1-Scores are similar, **Recall** is used as the tie-breaker to ensure the chosen model minimizes false negatives. The selected model is saved using `joblib`.

### 3.5 Prediction
A standalone `predict.py` script is implemented to demonstrate inference on new patient data. It loads the saved standard scaler and the best model, processes a sample set of 30 features, and outputs the diagnostic prediction ("Benign" or "Malignant").

## 4. Execution
The pipeline is fully automated and orchestrated through `main.py`, which systematically calls the modules from the `src/` directory.

## 5. Outputs
All visual outputs (graphs, correlation matrices, ROC curves) are saved in the `outputs/` directory. Trained models and preprocessors are saved in the `models/` directory.
