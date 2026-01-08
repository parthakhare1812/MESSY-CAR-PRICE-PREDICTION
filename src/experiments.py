import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
import pandas as pd
import numpy as np

def run_comparison(df):
    """
    Compares LightGBM with Imputation vs LightGBM Native.
    """
    X = df.drop('Price', axis=1)
    y = df['Price']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    results = {}
    
    # --- APPROACH 1: IMPUTATION (Filling with Mean) ---
    print("\n1️⃣  Training with Mean Imputation...")
    imputer = SimpleImputer(strategy='mean')
    X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=X.columns)
    X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=X.columns)
    
    model_imp = lgb.LGBMRegressor(random_state=42, verbose=-1)
    model_imp.fit(X_train_imp, y_train)
    preds_imp = model_imp.predict(X_test_imp)
    results['Imputed (Mean)'] = mean_absolute_error(y_test, preds_imp)
    
    # --- APPROACH 2: NATIVE HANDLING (Raw NaNs) ---
    print("2️⃣  Training with Native NaN Handling...")
    # LightGBM handles NaNs by default. We just pass the raw data.
    model_native = lgb.LGBMRegressor(random_state=42, verbose=-1)
    model_native.fit(X_train, y_train)
    preds_native = model_native.predict(X_test)
    results['Native LightGBM'] = mean_absolute_error(y_test, preds_native)
    
    return results, y_test, preds_imp, preds_native