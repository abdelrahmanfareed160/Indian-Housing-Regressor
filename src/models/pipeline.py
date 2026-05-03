from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import KNNImputer, SimpleImputer, IterativeImputer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder, PolynomialFeatures
from src.controllers.custom_transformers import OutlierDealer, CatImputer, TargetScaler

def get_pipeline():
    num_cols = ['BHK', 'Size', 'Bathroom', 'Total Floors', 'Floor']
    nominal_cols = ['Month', 'City', 'Tenant Preferred', 'Point of Contact']
    ordinal_cols = ['Area Type']
    
    custom_pipeline = Pipeline([
    ("outlier", OutlierDealer(num_cols[:-1])),
    ("cat_impute", CatImputer())
    ])

    num_pipeline = Pipeline([
        ("impute", IterativeImputer(random_state=42)),
        ("poly", PolynomialFeatures()),
        ("scaler", StandardScaler())
    ])

    nominal_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    ordinal_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OrdinalEncoder(categories=[['built area', 'carpet area', 'super area']],
                                handle_unknown="use_encoded_value", unknown_value=-1))
    ])

    preprocessing = ColumnTransformer([
        ("num", num_pipeline, num_cols),
        ("nom", nominal_pipeline, nominal_cols),
        ("ord", ordinal_pipeline, ordinal_cols)
    ])

    prep_pipeline = Pipeline([
        ("custom", custom_pipeline),
        ("prep", preprocessing)
    ])
    
    target_scaler = TargetScaler()
    
    return prep_pipeline, target_scaler