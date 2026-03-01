# Rossmann Store Sales Forecasting

A production-ready machine learning pipeline forecasting daily store sales using a **Hybrid PyTorch & XGBoost Architecture**.

## The Architecture Overview

This project moves beyond standard tabular regression by utilizing **Entity Embeddings** (learned via a Deep Neural Network) to capture complex, non-linear relationships between individual stores, which are then fed into a highly optimized Gradient Boosting Machine.

The codebase is strictly modularized for MLOps best practices:
* **`src/data_prep.py`:** Handles data engineering, missing value imputation, date parsing, and One-Hot Encoding using `ColumnTransformer`.
* **`src/embeddings.py`:** Defines a **PyTorch** Neural Network to learn 50-dimensional embeddings for high-cardinality categorical variables (Store IDs).
* **`src/train.py`:** The orchestration script. It merges the PyTorch embeddings with the tabular data and runs an **Optuna** hyperparameter search to train the final **XGBoost** model.
* **`src/evaluate.py`:** Decoupled evaluation logic utilizing **SHAP (Shapley Additive Explanations)** to translate mathematical feature importances into readable business insights.

## How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/byteforbeta/rossmann-sales-forecasting.git](https://github.com/byteforbeta/rossmann-sales-forecasting.git)
   cd rossmann-sales-forecasting
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Add the Data:**
   * Download the data from the [Kaggle Rossmann Store Sales Competition](https://www.kaggle.com/competitions/rossmann-store-sales/data).
   * Place `train.csv` and `store.csv` inside the `data/` directory (Note: The `data/` folder is ignored by Git to keep the repository lightweight).

4. **Run the Pipeline:**
   Execute the orchestrator to process data, generate deep learning embeddings, tune hyperparameters, and train the model:
   ```bash
   python src/train.py
   ```