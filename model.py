"""
Polynomial Regression Model
============================
Predicts YouTube video Views based on Like_count and Comment_Count
using Polynomial Regression on the YouTube Data Science Channels dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings

warnings.filterwarnings("ignore")


def load_and_clean_data(filepath):
    """Load CSV and clean the dataset."""
    print("=" * 60)
    print("  STEP 1: Loading & Cleaning Data")
    print("=" * 60)

    df = pd.read_csv(filepath)
    print(f"\n  Original dataset shape: {df.shape}")
    print(f"  Columns: {list(df.columns)}")

    # Show basic info
    print(f"\n  Data types:\n{df.dtypes.to_string()}")
    print(f"\n  Missing values:\n{df.isnull().sum().to_string()}")

    # Drop rows with missing values in key columns
    key_columns = ["Views", "Like_count", "Comment_Count"]
    df = df.dropna(subset=key_columns)

    # Convert to numeric (in case of any non-numeric entries)
    for col in key_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=key_columns)

    # Remove outliers using IQR method (optional but improves model)
    for col in key_columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df = df[(df[col] >= lower) & (df[col] <= upper)]

    print(f"\n  Cleaned dataset shape: {df.shape}")
    print(f"\n  Sample data (first 5 rows):")
    print(df[key_columns].head().to_string(index=False))

    return df


def exploratory_analysis(df):
    """Perform basic exploratory data analysis."""
    print("\n" + "=" * 60)
    print("  STEP 2: Exploratory Data Analysis")
    print("=" * 60)

    key_columns = ["Views", "Like_count", "Comment_Count"]

    print("\n  Descriptive Statistics:")
    print(df[key_columns].describe().to_string())

    # Correlation matrix
    corr = df[key_columns].corr()
    print("\n  Correlation Matrix:")
    print(corr.to_string())

    # Plot correlation heatmap
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Scatter: Likes vs Views
    axes[0].scatter(df["Like_count"], df["Views"], alpha=0.3, color="steelblue", s=10)
    axes[0].set_xlabel("Like Count")
    axes[0].set_ylabel("Views")
    axes[0].set_title("Like Count vs Views")

    # Scatter: Comments vs Views
    axes[1].scatter(df["Comment_Count"], df["Views"], alpha=0.3, color="coral", s=10)
    axes[1].set_xlabel("Comment Count")
    axes[1].set_ylabel("Views")
    axes[1].set_title("Comment Count vs Views")

    # Distribution of Views
    axes[2].hist(df["Views"], bins=50, color="mediumseagreen", edgecolor="black", alpha=0.7)
    axes[2].set_xlabel("Views")
    axes[2].set_ylabel("Frequency")
    axes[2].set_title("Distribution of Views")

    plt.tight_layout()
    plt.savefig("eda_plots.png", dpi=150)
    plt.show()
    print("\n  EDA plots saved to 'eda_plots.png'")


def build_polynomial_regression(df, degree=2):
    """Build and evaluate a Polynomial Regression model."""
    print("\n" + "=" * 60)
    print(f"  STEP 3: Polynomial Regression (degree={degree})")
    print("=" * 60)

    # Features and target
    X = df[["Like_count", "Comment_Count"]].values
    y = df["Views"].values

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\n  Training samples: {X_train.shape[0]}")
    print(f"  Testing samples:  {X_test.shape[0]}")

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Create polynomial features
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    X_train_poly = poly.fit_transform(X_train_scaled)
    X_test_poly = poly.transform(X_test_scaled)

    print(f"  Polynomial features count: {X_train_poly.shape[1]}")
    print(f"  Feature names: {poly.get_feature_names_out(['Like_count', 'Comment_Count'])}")

    # Fit model
    model = LinearRegression()
    model.fit(X_train_poly, y_train)

    # Predictions
    y_train_pred = model.predict(X_train_poly)
    y_test_pred = model.predict(X_test_poly)

    # Evaluation metrics
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    test_mae = mean_absolute_error(y_test, y_test_pred)

    print(f"\n  --- Model Performance ---")
    print(f"  Train R² Score: {train_r2:.4f}")
    print(f"  Test  R² Score: {test_r2:.4f}")
    print(f"  Test  RMSE:     {test_rmse:.2f}")
    print(f"  Test  MAE:      {test_mae:.2f}")

    # Plot: Actual vs Predicted
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].scatter(y_test, y_test_pred, alpha=0.3, color="steelblue", s=10)
    axes[0].plot(
        [y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        "r--", linewidth=2, label="Perfect Prediction"
    )
    axes[0].set_xlabel("Actual Views")
    axes[0].set_ylabel("Predicted Views")
    axes[0].set_title(f"Actual vs Predicted (Degree={degree})")
    axes[0].legend()

    # Residuals plot
    residuals = y_test - y_test_pred
    axes[1].scatter(y_test_pred, residuals, alpha=0.3, color="coral", s=10)
    axes[1].axhline(y=0, color="black", linestyle="--", linewidth=1)
    axes[1].set_xlabel("Predicted Views")
    axes[1].set_ylabel("Residuals")
    axes[1].set_title("Residuals Plot")

    plt.tight_layout()
    plt.savefig("regression_results.png", dpi=150)
    plt.show()
    print("  Results plots saved to 'regression_results.png'")

    return model, poly, scaler, test_r2


def compare_degrees(df, max_degree=5):
    """Compare polynomial regression across different degrees."""
    print("\n" + "=" * 60)
    print("  STEP 4: Comparing Polynomial Degrees (1 to 5)")
    print("=" * 60)

    X = df[["Like_count", "Comment_Count"]].values
    y = df["Views"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results = []

    for degree in range(1, max_degree + 1):
        poly = PolynomialFeatures(degree=degree, include_bias=False)
        X_train_poly = poly.fit_transform(X_train_scaled)
        X_test_poly = poly.transform(X_test_scaled)

        model = LinearRegression()
        model.fit(X_train_poly, y_train)

        train_r2 = r2_score(y_train, model.predict(X_train_poly))
        test_r2 = r2_score(y_test, model.predict(X_test_poly))
        rmse = np.sqrt(mean_squared_error(y_test, model.predict(X_test_poly)))

        results.append({
            "Degree": degree,
            "Train_R2": train_r2,
            "Test_R2": test_r2,
            "RMSE": rmse,
        })
        print(f"  Degree {degree}: Train R²={train_r2:.4f}, Test R²={test_r2:.4f}, RMSE={rmse:.2f}")

    results_df = pd.DataFrame(results)

    # Plot comparison
    fig, ax1 = plt.subplots(figsize=(10, 6))

    ax1.plot(results_df["Degree"], results_df["Train_R2"], "bo-", label="Train R²", linewidth=2)
    ax1.plot(results_df["Degree"], results_df["Test_R2"], "rs-", label="Test R²", linewidth=2)
    ax1.set_xlabel("Polynomial Degree", fontsize=12)
    ax1.set_ylabel("R² Score", fontsize=12)
    ax1.set_title("Polynomial Degree vs R² Score", fontsize=14)
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(results_df["Degree"], results_df["RMSE"], "g^-", label="RMSE", linewidth=2)
    ax2.set_ylabel("RMSE", fontsize=12)
    ax2.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig("degree_comparison.png", dpi=150)
    plt.show()
    print("\n  Degree comparison plot saved to 'degree_comparison.png'")

    # Find best degree
    best = results_df.loc[results_df["Test_R2"].idxmax()]
    print(f"\n  ✅ Best degree: {int(best['Degree'])} (Test R² = {best['Test_R2']:.4f})")

    return int(best["Degree"])


def predict_new(model, poly, scaler, likes, comments):
    """Predict views for new data."""
    new_data = np.array([[likes, comments]])
    new_scaled = scaler.transform(new_data)
    new_poly = poly.transform(new_scaled)
    prediction = model.predict(new_poly)[0]
    return max(0, prediction)  # Views can't be negative


def main():
    """Main execution pipeline."""
    print("\n" + "🔷" * 30)
    print("  POLYNOMIAL REGRESSION — YouTube Views Predictor")
    print("🔷" * 30 + "\n")

    # 1. Load and clean data
    filepath = "Youtube_dataset_all_dataScience_channels.csv"
    df = load_and_clean_data(filepath)

    # 2. Exploratory analysis
    exploratory_analysis(df)

    # 3. Compare polynomial degrees to find the best one
    best_degree = compare_degrees(df, max_degree=5)

    # 4. Build final model with best degree
    model, poly, scaler, r2 = build_polynomial_regression(df, degree=best_degree)

    # 5. Example predictions
    print("\n" + "=" * 60)
    print("  STEP 5: Sample Predictions")
    print("=" * 60)

    test_cases = [
        (500, 50),
        (2000, 200),
        (5000, 500),
        (10000, 1000),
    ]

    print(f"\n  {'Likes':>10} {'Comments':>10} {'Predicted Views':>18}")
    print(f"  {'-'*10} {'-'*10} {'-'*18}")
    for likes, comments in test_cases:
        pred = predict_new(model, poly, scaler, likes, comments)
        print(f"  {likes:>10,} {comments:>10,} {pred:>18,.0f}")

    print("\n" + "=" * 60)
    print(f"  ✅ Model complete! Final R² = {r2:.4f}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()