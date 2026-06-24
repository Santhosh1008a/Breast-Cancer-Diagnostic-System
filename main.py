import os
import sys

# Add src to the Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.eda import perform_eda
from src.preprocessing import preprocess_data
from src.train_model import train_models
from src.evaluate import evaluate_and_select_best_model

def run_pipeline():
    print("=========================================")
    print("  Breast Cancer Diagnostic System Pipeline")
    print("=========================================")

    # 1. Exploratory Data Analysis
    print("\n--- Phase 1: Exploratory Data Analysis ---")
    perform_eda()

    # 2. Data Preprocessing
    print("\n--- Phase 2: Data Preprocessing ---")
    X_train, X_test, y_train, y_test = preprocess_data()

    # 3. Model Training
    print("\n--- Phase 3: Model Training ---")
    trained_models = train_models(X_train, y_train)

    # 4. Model Evaluation & Best Model Selection
    print("\n--- Phase 4: Model Evaluation ---")
    best_model_name, best_model, results_df = evaluate_and_select_best_model(trained_models, X_test, y_test)

    print("\n=========================================")
    print(f" Pipeline Complete! Best Model: {best_model_name}")
    print("=========================================")
    print("You can now run `python src/predict.py` to see a demonstration of predictions.")

if __name__ == "__main__":
    run_pipeline()
