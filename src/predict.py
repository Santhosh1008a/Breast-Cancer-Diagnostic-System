import joblib
import pandas as pd
import numpy as np

def predict_patient_diagnosis(features):
    """
    Given a list or array of 30 features, predict if the tumor is Benign or Malignant.
    """
    # Load the saved scaler and best model
    try:
        scaler = joblib.load('models/scaler.joblib')
        model = joblib.load('models/best_model.joblib')
    except FileNotFoundError:
        print("Error: Saved model or scaler not found. Please run the training pipeline first.")
        return

    # Standardize the features
    features_array = np.array(features).reshape(1, -1)

    # Normally, we'd need the exact column names to avoid warnings from StandardScaler
    # But for a simple array input, we can bypass the warning by just scaling the raw values.
    # Alternatively, since we fit on a DataFrame, doing it cleanly:

    # We will just transform directly. Scikit-learn might warn about feature names if
    # it was fit with a DataFrame, so let's suppress that by converting to a DataFrame
    # with dummy columns if needed, or simply ignoring it for the demonstration.
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        features_scaled = scaler.transform(features_array)
        # Make prediction
        prediction = model.predict(features_scaled)[0]

    # In Breast Cancer Wisconsin dataset:
    # 0 = Malignant, 1 = Benign
    class_name = "Benign" if prediction == 1 else "Malignant"

    return class_name

if __name__ == "__main__":
    # Hardcoded sample patient data for demonstration purposes
    # These are 30 features typically found in the Breast Cancer Wisconsin dataset.
    # We'll use a sample that represents a likely "Malignant" case
    # (high radius, perimeter, area, etc.) for demonstration.

    sample_patient_features = [
        17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871,
        1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193,
        25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189
    ]

    print("--- Breast Cancer Diagnostic System ---")
    print("Evaluating new patient data...")
    print(f"Features Provided: {len(sample_patient_features)} values.")

    diagnosis = predict_patient_diagnosis(sample_patient_features)

    if diagnosis:
        print(f"\n>> PREDICTED DIAGNOSIS: {diagnosis.upper()} <<")
