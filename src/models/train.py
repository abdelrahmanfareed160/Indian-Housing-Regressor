import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from contextlib import contextmanager
from tqdm import tqdm
from sklearn.pipeline import Pipeline
from src.utils.config import get_settings
from src.models.pipeline import get_pipeline
from scipy.stats import randint
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.metrics import root_mean_squared_error

@contextmanager
def tqdm_joblib(tqdm_object):
    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_batch_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_batch_callback
        tqdm_object.close()

def train_model(X_train, y_train, model_name, model, param_dist):
    prep_pipeline, target_scaler = get_pipeline()
    
    y_train_scaled = target_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
    
    train_pipeline = Pipeline([
        ("prep", prep_pipeline),
        ("model", model)
    ])
    
    n_iter = 20
    cv = 5
    
    model_random_search = RandomizedSearchCV(
        estimator=train_pipeline,
        param_distributions=param_dist,
        n_iter=n_iter,
        cv=cv,
        scoring='neg_root_mean_squared_error',
        n_jobs=-1,
        verbose=0,
        random_state=42
    )
    
    total_tasks = n_iter * cv
    with tqdm_joblib(tqdm(desc=model_name, total=total_tasks)):
        model_random_search.fit(X_train, y_train_scaled)
    
    return model_random_search, target_scaler

def evaluate_model(model, X_test, y_test, target_scaler):
    y_pred_scaled = model.predict(X_test)
    y_pred = target_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
    rmse = root_mean_squared_error(y_test, y_pred)
    return rmse

def main():
    settings = get_settings()
    
    plots_dir = "reports/figures"
    os.makedirs(plots_dir, exist_ok=True)
    
    train_data = pd.read_csv(settings.TRAIN_DATA_PATH)
    test_data = pd.read_csv(settings.TEST_DATA_PATH)
    
    X_train = train_data.drop(columns=['Rent'])
    y_train = train_data['Rent'].to_numpy()
    
    X_test = test_data.drop(columns=['Rent'])
    y_test = test_data['Rent'].to_numpy()
    
    models = [
        {
            'name': 'Random Forest Regressor',
            'estimator': RandomForestRegressor(random_state=settings.RANDOM_STATE),
            'param_dist': {
                'prep__custom__outlier__replace_nans': [False, True],
                'prep__prep__num__poly__degree': [1, 2, 3, 4],
                "model__n_estimators": randint(100, 500),
                "model__max_depth": randint(3, 20),
                "model__min_samples_split": randint(2, 10),
                "model__min_samples_leaf": randint(1, 5),
                "model__max_features": ["sqrt", "log2", None],
                "model__bootstrap": [True, False]
            }
        },
        {
            'name': 'Decision Tree Regressor',
            'estimator': DecisionTreeRegressor(random_state=settings.RANDOM_STATE),
            'param_dist': {
                'prep__custom__outlier__replace_nans': [False, True],
                'prep__prep__num__poly__degree': [1, 2, 3, 4],
                "model__max_depth": randint(3, 20),
                "model__min_samples_split": randint(2, 10),
                "model__min_samples_leaf": randint(1, 5),
                "model__max_features": ["sqrt", "log2", None]
            }
        },
        {
            'name': 'Support Vector Regressor',
            'estimator': SVR(),
            'param_dist': {
                'prep__custom__outlier__replace_nans': [False, True],
                'prep__prep__num__poly__degree': [1, 2, 3, 4],
                "model__kernel": ["linear", "rbf"],
                "model__C": [0.1, 1.0, 10.0, 100.0],
                "model__gamma": ["scale", "auto"],
                "model__epsilon": [0.01, 0.1, 0.2, 0.5]
            }
        }
    ]
    
    results = []
    
    for model_info in models:
        print(f"\nInitializing {model_info['name']}...")
        model_random_search, target_scaler = train_model(X_train, y_train, model_info['name'], model_info['estimator'], model_info['param_dist'])
        
        best_model = model_random_search.best_estimator_
        rmse = evaluate_model(best_model, X_test, y_test, target_scaler)
        
        print(f"{model_info['name']} Best Params: {model_random_search.best_params_}")
        print(f"{model_info['name']} RMSE: {rmse:.4f}")
        
        results.append({
            'Model': model_info['name'],
            'RMSE': rmse
        })
        
    results_df = pd.DataFrame(results).sort_values(by='RMSE', ascending=False)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(data=results_df, x='RMSE', y='Model', hue='Model', palette='viridis', legend=False)
    plt.xlabel('RMSE (Lower is Better)')
    plt.ylabel('Model')
    plt.title('Model Performance Comparison')
    plt.tight_layout()
    
    plot_path = os.path.join(plots_dir, 'model_comparison.png')
    plt.savefig(plot_path)
    plt.close()
    
    print(f"\n{'='*50}")
    print(f"📊 Comparison plot saved successfully to: {plot_path}")
    
    best_model_name = results_df.iloc[-1]['Model']
    best_rmse = results_df.iloc[-1]['RMSE']
    print(f"🏆 Best Overall Model: {best_model_name} with RMSE: {best_rmse:.4f}")
    print(f"{'='*50}\n")

if __name__ == "__main__":
    main()