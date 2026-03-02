import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Note: seaborn is allowed for static plots, but matplotlib must handle final drawing.

# -------------------------------------------------------------
# Visualization Module for Handwriting Project
# -------------------------------------------------------------
# This script generates:
# 1. Histograms of all 6 features
# 2. Scatter plot showing relationship between key features
# 3. Correlation heatmap
# 4. Accuracy bar chart (if accuracy CSV exists)
# -------------------------------------------------------------

FEATURES = [
    "baseline_slope",
    "top_margin",
    "size_ratio",
    "spacing_ratio",
    "avg_pressure",
    "slant_angle"
]


def load_features(csv_path="handwriting_features.csv"):
    """Load the main feature dataset."""
    return pd.read_csv(csv_path)


def plot_feature_histograms(df):
    """Plot histogram for each handwriting feature."""
    for col in FEATURES:
        plt.figure(figsize=(6, 4))
        plt.hist(df[col].dropna(), bins=20)
        plt.title(f"Distribution of {col}")
        plt.xlabel(col)
        plt.ylabel("Count")
        plt.tight_layout()
        plt.show()


def plot_scatter(df, x="slant_angle", y="baseline_slope"):
    """Scatter plot showing relationship between two features."""
    plt.figure(figsize=(6, 4))
    plt.scatter(df[x], df[y], alpha=0.7)
    plt.title(f"{x} vs {y}")
    plt.xlabel(x)
    plt.ylabel(y)
    plt.tight_layout()
    plt.show()


def plot_correlation_heatmap(df):
    """Generate a heatmap showing correlation between all features."""
    corr = df[FEATURES].corr()

    plt.figure(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.show()


def plot_accuracy_barchart(csv_path="accuracy_results.csv"):
    """
    Plot accuracy per trait if accuracy CSV exists.
    Expected CSV format:
    trait,accuracy
    introvert,0.81
    extrovert,0.74
    ...
    """
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print("accuracy_results.csv not found. Skipping accuracy plot.")
        return

    plt.figure(figsize=(8, 5))
    plt.bar(df["trait"], df["accuracy"])
    plt.title("Classifier Accuracy per Trait")
    plt.xlabel("Trait")
    plt.ylabel("Accuracy")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()


# -----------------------------------------------------------------
# Main execution (when running directly)
# -----------------------------------------------------------------
if __name__ == "__main__":
    df = load_features()

    print("\nGenerating visualization graphs...\n")
    plot_feature_histograms(df)
    plot_scatter(df)
    plot_correlation_heatmap(df)
    plot_accuracy_barchart()

    print("\nAll visualizations generated successfully!\n")
