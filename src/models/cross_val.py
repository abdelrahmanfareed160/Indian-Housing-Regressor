import numpy as np
import pandas as pd
from src.models.pipeline import get_pipeline
from src.utils.config import get_settings
from sklearn.model_selection import cross_validate
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import Pipeline

def main():
    settings = get_settings()
    
    df = pd.read_csv(settings.TRAIN_DATA_PATH)
    X_train = df.drop(columns=["Rent"])
    y_train = df["Rent"].to_numpy()
    
    prep_pipeline, target_scaler = get_pipeline()
    y_train = target_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()
    
    models = {
        "Random Forest Regressor": RandomForestRegressor(random_state=settings.RANDOM_STATE),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=settings.RANDOM_STATE),
        "Support Vector Regressor": SVR()
    }
    results = {}
    scoring = {
        "mse": "neg_mean_squared_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2"
    }
    
    for name, model in models.items():
        temp_pl = Pipeline([
            ("prep", prep_pipeline),
            ("model", model)
        ])
        cv = cross_validate(temp_pl, X_train, y_train,
                            scoring=scoring, cv=5, return_train_score=False)
        mean_mse = -cv['test_mse'].mean()
        min_mse = -cv['test_mse'].max()
        mean_rmse = -cv['test_rmse'].mean()
        min_rmse = -cv['test_rmse'].max()
        mean_r2 = cv['test_r2'].mean()
        max_r2 = cv['test_r2'].max()
        results[name] = [mean_mse, min_mse, mean_rmse, min_rmse, mean_r2, max_r2]
        
    results_df = pd.DataFrame(results, index=["Mean MSE", "Min MSE", "Mean RMSE", "Min RMSE", "Mean R2", "Max R2"]).T
    results_df = results_df.sort_values(by="Mean RMSE")
    print(results_df)
    
if __name__ == "__main__":
    main()
        
