import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier

def perform_eda():
    """
    Perform Exploratory Data Analysis on the Breast Cancer Wisconsin dataset.
    Saves visualizations to the outputs/ directory.
    """
    print("Starting Exploratory Data Analysis (EDA)...")

    # Load dataset
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df['target'] = data.target

    # Ensure outputs directory exists
    os.makedirs('outputs', exist_ok=True)

    # Set plotting style
    sns.set_theme(style="whitegrid")

    # 1. Target class distribution
    plt.figure(figsize=(6, 4))
    ax = sns.countplot(x='target', data=df, hue='target', palette='viridis', legend=False)
    plt.title('Target Class Distribution')
    plt.xlabel('Class (0: Malignant, 1: Benign)')
    plt.ylabel('Count')
    # Add count labels
    for p in ax.patches:
        ax.annotate(f'{p.get_height()}', (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center', xytext=(0, 5), textcoords='offset points')
    plt.savefig('outputs/target_distribution.png', bbox_inches='tight')
    plt.close()

    # 2. Correlation heatmap
    plt.figure(figsize=(24, 20))
    corr = df.corr()
    sns.heatmap(corr, annot=False, cmap='coolwarm', fmt=".2f", linewidths=0.5)
    plt.title('Feature Correlation Heatmap')
    plt.savefig('outputs/correlation_heatmap.png', bbox_inches='tight')
    plt.close()

    # Features to plot distributions for
    features_to_plot = ['mean radius', 'mean texture', 'mean perimeter', 'mean area']

    # 3-6. Distributions
    for feature in features_to_plot:
        plt.figure(figsize=(8, 5))
        sns.histplot(data=df, x=feature, hue='target', kde=True, palette='viridis', element='step')
        plt.title(f'Distribution of {feature.title()}')
        plt.xlabel(feature.title())
        plt.ylabel('Frequency')
        plt.savefig(f'outputs/{feature.replace(" ", "_")}_distribution.png', bbox_inches='tight')
        plt.close()

    # 7. Feature Importance Chart
    # Use a Random Forest to determine feature importance
    X = df.drop('target', axis=1)
    y = df['target']

    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X, y)

    importance_df = pd.DataFrame({
        'Feature': X.columns,
        'Importance': rf.feature_importances_
    }).sort_values(by='Importance', ascending=False)

    plt.figure(figsize=(12, 8))
    sns.barplot(x='Importance', y='Feature', data=importance_df.head(15), hue='Feature', palette='viridis', legend=False)
    plt.title('Top 15 Feature Importances (Random Forest)')
    plt.xlabel('Relative Importance')
    plt.ylabel('Feature')
    plt.savefig('outputs/feature_importance.png', bbox_inches='tight')
    plt.close()

    # 8. Pairplot of important features
    top_5_features = importance_df.head(5)['Feature'].tolist()

    # Add target back for pairplot hue
    pairplot_cols = top_5_features + ['target']

    pairplot = sns.pairplot(df[pairplot_cols], hue='target', palette='viridis', corner=True)
    pairplot.fig.suptitle('Pairplot of Top 5 Important Features', y=1.02)
    pairplot.savefig('outputs/important_features_pairplot.png', bbox_inches='tight')
    plt.close()

    print("EDA completed. Visualizations saved to outputs/ directory.")

if __name__ == "__main__":
    perform_eda()
