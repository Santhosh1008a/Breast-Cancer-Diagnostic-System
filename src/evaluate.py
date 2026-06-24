import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc, roc_auc_score
)

def evaluate_and_select_best_model(trained_models, X_test, y_test):
    """
    Evaluate trained models, plot ROC curves, create a comparison table,
    and select the best model based on F1-Score (and Recall as tie-breaker).
    Saves the best model and relevant evaluation plots.
    """
    print("Starting Model Evaluation...")

    os.makedirs('outputs', exist_ok=True)
    os.makedirs('models', exist_ok=True)

    results = []

    # Setup ROC curve plot
    plt.figure(figsize=(10, 8))

    best_model_name = None
    best_model = None
    best_f1 = -1
    best_recall = -1

    for name, model in trained_models.items():
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        # Calculate ROC AUC if probabilities are available
        roc_auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else np.nan

        results.append({
            "Model": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "ROC-AUC": roc_auc
        })

        # ROC Curve
        if y_pred_proba is not None:
            fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
            plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.3f})')

        # Determine best model based on F1-Score, then Recall
        # A small threshold (e.g., 0.001) could be used to say "similar F1 scores",
        # but here we'll rigorously use F1, and fallback if they are identical, or
        # we can prioritize F1 heavily. For practical tie-breaking:
        if f1 > best_f1:
            best_f1 = f1
            best_recall = rec
            best_model_name = name
            best_model = model
        elif f1 == best_f1 and rec > best_recall:
            # Tie breaker: Recall
            best_recall = rec
            best_model_name = name
            best_model = model

        # Save individual confusion matrices
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                    xticklabels=['Malignant', 'Benign'], yticklabels=['Malignant', 'Benign'])
        plt.title(f'Confusion Matrix: {name}')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.savefig(f'outputs/confusion_matrix_{name.replace(" ", "_").lower()}.png', bbox_inches='tight')

        # Keep a general one for the best model or latest one as 'confusion_matrix.png'
        if name == best_model_name or best_model_name is None:
            plt.savefig('outputs/confusion_matrix.png', bbox_inches='tight')
        plt.close()

    # Finish ROC curve plot
    plt.plot([0, 1], [0, 1], 'k--', label='Random Chance')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curves')
    plt.legend(loc="lower right")
    plt.savefig('outputs/roc_curve.png', bbox_inches='tight')
    plt.close()

    # Print results summary
    results_df = pd.DataFrame(results)
    print("\nModel Evaluation Results:")
    print(results_df.to_string(index=False))

    print(f"\nBest Model Selected: {best_model_name} (F1: {best_f1:.4f}, Recall: {best_recall:.4f})")

    # Save best model classification report to text
    y_pred_best = best_model.predict(X_test)
    report = classification_report(y_test, y_pred_best, target_names=['Malignant', 'Benign'])

    with open('outputs/best_model_report.txt', 'w') as f:
        f.write(f"Best Model: {best_model_name}\n\n")
        f.write("Classification Report:\n")
        f.write(report)

    # Save the best model
    model_path = 'models/best_model.joblib'
    joblib.dump(best_model, model_path)
    print(f"Best model saved to {model_path}")

    return best_model_name, best_model, results_df

if __name__ == "__main__":
    from preprocessing import preprocess_data
    from train_model import train_models

    X_train, X_test, y_train, y_test = preprocess_data()
    trained_models = train_models(X_train, y_train)
    evaluate_and_select_best_model(trained_models, X_test, y_test)
