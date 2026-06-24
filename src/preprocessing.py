import os
import pandas as pd
import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def preprocess_data():
    """
    Load data, split into train and test sets, and apply standard scaling.
    Saves the scaler to models/scaler.joblib.
    Returns:
        X_train_scaled, X_test_scaled, y_train, y_test
    """
    print("Starting Data Preprocessing...")

    # Load dataset
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name='target')

    # Check for missing values (informational)
    missing_values = X.isnull().sum().sum()
    print(f"Missing values found: {missing_values}")
    if missing_values > 0:
        print("Handling missing values (filling with mean)...")
        X = X.fillna(X.mean())

    # Train-test split (80/20)
    print("Performing 80/20 train-test split...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # Feature scaling using StandardScaler
    print("Applying StandardScaler...")
    scaler = StandardScaler()

    # Fit on training data and transform both train and test
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Convert scaled data back to DataFrame for better usability down the line if needed
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X.columns)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X.columns)

    # Save the scaler
    os.makedirs('models', exist_ok=True)
    scaler_path = 'models/scaler.joblib'
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved to {scaler_path}")

    print("Data Preprocessing completed.")
    return X_train_scaled, X_test_scaled, y_train, y_test

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = preprocess_data()
    print(f"Training features shape: {X_train.shape}")
    print(f"Testing features shape: {X_test.shape}")
