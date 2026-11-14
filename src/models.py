"""Model definitions shared by the notebooks."""
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

SEED = 42


def make_linear():
    # The scaler is fit on training data only, inside the pipeline
    return make_pipeline(StandardScaler(), LinearRegression())


def make_rf(**params):
    return RandomForestRegressor(random_state=SEED, n_jobs=-1, **params)


def make_xgb(**params):
    return XGBRegressor(random_state=SEED, n_jobs=-1, tree_method="hist", **params)


def make_models(rf_params, xgb_params):
    return {
        "LinearRegression": make_linear(),
        "RandomForest": make_rf(**rf_params),
        "XGBoost": make_xgb(**xgb_params),
    }
