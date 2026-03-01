import matplotlib.pyplot as plt
import pandas as pd
import xgboost as xgb
import shap

def plot_feature_importance(model, feature_names):
    """Generates and saves the standard XGBoost feature importance plot."""
    print("Generating feature importance plot...")
    importances = model.feature_importances_
    
    feature_series = pd.Series(importances, index=feature_names).sort_values(ascending=True)
    
    plt.figure(figsize=(10, 8))
    feature_series[-15:].plot(kind='barh', color='skyblue')
    plt.title('Top 15 Most Important Features')
    plt.tight_layout()
    plt.savefig('feature_importance.png')
    print("Plot saved as feature_importance.png")

def generate_shap_explanation(shap_values, features, base_val, prediction):
    """Converts complex SHAP math into a business-friendly text summary."""
    explanation = f"The baseline average sales is ${base_val:,.2f}. The model predicted ${prediction:,.2f}.\n"
    
    feature_impacts = list(zip(features, shap_values))
    feature_impacts.sort(key=lambda x: abs(x[1]), reverse=True)
    
    top_positives = [x for x in feature_impacts if x[1] > 0]
    top_negatives = [x for x in feature_impacts if x[1] < 0]
    
    if top_positives:
        top_pos = top_positives[0]
        explanation += f"The biggest upward driver was {top_pos[0]}, adding ${top_pos[1]:,.2f}. \n"
        
    if top_negatives:
        top_neg = top_negatives[0]
        explanation += f"The biggest downward drag was {top_neg[0]}, reducing the forecast by ${abs(top_neg[1]):,.2f}."
        
    return explanation

def evaluate_model(model_path, X_test):
    """Main wrapper function to run all evaluations."""
    print("Loading trained model...")
    model = xgb.XGBRegressor()
    model.load_model(model_path)
    
    plot_feature_importance(model, X_test.columns)
    
    print("Initializing SHAP Tree Explainer (This may take a moment)...")
    explainer = shap.TreeExplainer(model)
    
    # We take just the first 100 rows so SHAP doesn't take 2 hours to compute
    X_sample = X_test.iloc[:100]
    shap_values = explainer.shap_values(X_sample)
    
    base_val = explainer.expected_value
    single_row_shap = shap_values[0] 
    prediction = model.predict(X_test.iloc[[0]])[0]
    
    text_explanation = generate_shap_explanation(single_row_shap, X_test.columns, base_val, prediction)
    print("\n--- Example AI Explanation for Row 0 ---")
    print(text_explanation)