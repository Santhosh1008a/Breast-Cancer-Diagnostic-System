# Breast Cancer Diagnostic System

## Project Overview
This project is an end-to-end Machine Learning pipeline designed to classify breast cancer tumors as either **Benign** or **Malignant** using the Breast Cancer Wisconsin dataset. It encompasses exploratory data analysis, data preprocessing, model training, evaluation, and prediction.

**Project Scope:**
The scope of this project includes:
- **Exploratory Data Analysis (EDA):** Visualizing data distribution, feature correlation, and determining feature importance.
- **Data Preprocessing:** Handling any missing values, scaling features using `StandardScaler`, and splitting the data into training and testing sets.
- **Model Training:** Training multiple machine learning algorithms including Logistic Regression, Decision Tree Classifier, Random Forest Classifier, and Support Vector Machine (SVM).
- **Model Evaluation:** Comparing models based on metrics such as Accuracy, Precision, Recall, F1-Score, and ROC-AUC. Selecting the best model with an emphasis on F1-Score and Recall (to minimize false negatives in a medical context).
- **Prediction:** A script to predict the tumor class for new patient data.

## Intern Information
* **Intern ID:** CTTS057
* **Full Name:** Santhosh Kumar.S
* **No. of Weeks:** 6 Weeks

## Screenshots & Outputs

### Terminal Execution
![Terminal Execution](screenshots/terminal_execution.png)

### Prediction Output
![Prediction Output](screenshots/prediction_output.png)

### Model Comparison
![Model Comparison](screenshots/model_comparison.png)

### ROC Curve
![ROC Curve](screenshots/roc_curve.png)

### Confusion Matrix
![Confusion Matrix](screenshots/confusion_matrix.png)

### Feature Importance
![Feature Importance](screenshots/feature_importance.png)

## Folder Structure
```text
Breast-Cancer-Diagnostic-System/
│
├── dataset/            # Contains dataset details (if any exported)
├── screenshots/        # For project demonstration screenshots
├── outputs/            # Generated EDA visualizations and evaluation plots
├── models/             # Saved models and scalers
├── src/
│   ├── eda.py          # Exploratory Data Analysis script
│   ├── preprocessing.py# Data preparation and scaling script
│   ├── train_model.py  # Model training script
│   ├── evaluate.py     # Model evaluation script
│   └── predict.py      # Inference script for new patient data
│
├── README.md           # Project summary (this file)
├── documentation.md    # Detailed project documentation
├── requirements.txt    # Python dependencies
├── main.py             # Main execution script
└── .gitignore          # Git ignore rules
```

## Setup and Installation

1. Clone the repository.
2. Create a virtual environment (optional but recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run the complete pipeline:
   ```bash
   python main.py
   ```
5. Run the prediction script for a demonstration:
   ```bash
   python src/predict.py
   ```
