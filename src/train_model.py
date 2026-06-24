import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV

def train_models(X_train, y_train):
    """
    Train multiple classification models.
    Returns:
        A dictionary of trained models.
    """
    print("Starting Model Training...")
    models = {
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        # CalibratedClassifierCV is used instead of probability=True due to deprecation in sklearn 1.9
        "SVM": CalibratedClassifierCV(SVC(kernel='rbf', random_state=42), ensemble=False)
    }

    trained_models = {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        trained_models[name] = model

    print("Model Training completed.")
    return trained_models

if __name__ == "__main__":
    from preprocessing import preprocess_data
    X_train, X_test, y_train, y_test = preprocess_data()
    models = train_models(X_train, y_train)
    print(f"Trained models: {list(models.keys())}")
