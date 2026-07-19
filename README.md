# YouTube Views Predictor (Polynomial Regression)

This project builds a Polynomial Regression model to predict the number of **Views** a YouTube video will get based on its **Like Count** and **Comment Count**. The model is trained on a dataset containing statistics from Data Science YouTube channels.

## Project Structure

- `model.py`: The main Python script containing the entire data pipeline (loading, cleaning, EDA, model training, evaluation, and prediction).
- `Youtube_dataset_all_dataScience_channels.csv`: The dataset used for training and testing.
- Output Image Files:
  - `eda_plots.png`: Exploratory Data Analysis plots (scatter plots and distribution of views).
  - `degree_comparison.png`: A line plot comparing the R² score and RMSE across polynomial degrees 1 to 5 to select the optimal model complexity.
  - `regression_results.png`: Scatter plots showing Actual vs Predicted views and a residuals plot for the final model.

## How It Works

1. **Data Loading & Cleaning**: Loads the CSV, removes missing values, ensures numerical data types, and removes outliers using the Interquartile Range (IQR) method.
2. **Exploratory Data Analysis (EDA)**: Computes descriptive statistics and correlations, generating visualizations to understand data distributions.
3. **Model Selection**: Evaluates Polynomial Regression models from degree 1 to 5 to find the best fit (highest R² score on the test set).
4. **Final Model**: Trains the final model using the best degree found, scales features using `StandardScaler`, and evaluates it.
5. **Predictions**: Provides sample predictions for given Like and Comment counts.

## Getting Started

### Prerequisites

Ensure you have Python installed. It is recommended to use a virtual environment.

### Installation

Install the required dependencies using pip:

```bash
pip install -r requirements.txt
```

### Running the Model

Execute the script to run the complete pipeline:

```bash
python model.py
```

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
