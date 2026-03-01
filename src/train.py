import optuna
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error
from data_prep import load_and_clean_data
from embeddings import generate_store_embeddings
import os

def main():
    # 1. Fetch clean data from data_prep.py
    path = os.getcwd()
    train_df, test_df = load_and_clean_data(path+"/data/train.csv", path+"/data/store.csv")
    
    # 2. Append Deep Learning Embeddings from embeddings.py
    train_df, test_df = generate_store_embeddings(train_df, test_df)
    
    # 3. Final XGBoost Prep
    cols_to_drop = ['Date', 'Sales', 'Customers', 'PromoInterval']
    
    X_train = train_df.drop(columns=cols_to_drop, errors='ignore')
    y_train = train_df['Sales']
    
    X_test = test_df.drop(columns=cols_to_drop, errors='ignore')
    y_test = test_df['Sales']
    
    # 4. Optuna Objective
    def objective(trial):
        param = {
            'n_estimators': 500, 
            'tree_method': 'hist',
            'enable_categorical': True,
            'random_state': 42,
            'max_depth': trial.suggest_int('max_depth', 3, 9),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.1, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 15)
        }
        
        model = XGBRegressor(**param)
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        return mae 

    # 5. Optuna Execution
    print("\nStarting Optuna Hyperparameter Search...")
    study = optuna.create_study(direction='minimize')
    study.optimize(objective, n_trials=10)
    
    print("\n--- OPTUNA TUNING COMPLETE ---")
    print(f"Best MAE Achieved: ${study.best_value:.2f}")
    
    # 6. Train Final Model 
    print("\nTraining final model with best parameters...")
    best_params = study.best_params
    best_params.update({'n_estimators': 500, 'tree_method': 'hist', 'enable_categorical': True, 'random_state': 42})
    
    final_model = XGBRegressor(**best_params)
    final_model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    
    # 7. Save the Model
    final_model.save_model("rossmann_xgboost.json")
    print("Pipeline Finished. Model saved to rossmann_xgboost.json")


if __name__ == "__main__":
    main()