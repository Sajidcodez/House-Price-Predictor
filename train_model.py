"""Train an ensemble for the Kaggle House Prices competition.

Run with:
    ./.venv/bin/python train_model.py
"""

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from xgboost import XGBRegressor

TRAIN_PATH = "train.csv"
TEST_PATH = "test.csv"
SUBMISSION_PATH = "submission.csv"
RANDOM_STATE = 42

# Chosen using five-fold out-of-fold predictions. They sum to one.
XGBOOST_WEIGHT = 0.20
LASSO_WEIGHT = 0.30
GRADIENT_BOOSTING_WEIGHT = 0.30
CATBOOST_WEIGHT = 0.20

QUALITY_SCORES = {"Ex": 5, "Gd": 4, "TA": 3, "Fa": 2, "Po": 1}
ORDINAL_FEATURES = {
    "ExterQual": QUALITY_SCORES,
    "ExterCond": QUALITY_SCORES,
    "BsmtQual": QUALITY_SCORES,
    "BsmtCond": QUALITY_SCORES,
    "HeatingQC": QUALITY_SCORES,
    "KitchenQual": QUALITY_SCORES,
    "FireplaceQu": QUALITY_SCORES,
    "GarageQual": QUALITY_SCORES,
    "GarageCond": QUALITY_SCORES,
    "PoolQC": QUALITY_SCORES,
    "BsmtExposure": {"Gd": 4, "Av": 3, "Mn": 2, "No": 1},
    "BsmtFinType1": {"GLQ": 6, "ALQ": 5, "BLQ": 4, "Rec": 3, "LwQ": 2, "Unf": 1},
    "BsmtFinType2": {"GLQ": 6, "ALQ": 5, "BLQ": 4, "Rec": 3, "LwQ": 2, "Unf": 1},
    "GarageFinish": {"Fin": 3, "RFn": 2, "Unf": 1},
    "Fence": {"GdPrv": 4, "MnPrv": 3, "GdWo": 2, "MnWw": 1},
}


def add_house_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add useful aggregate features available before a house is sold."""
    data = frame.copy()

    # This is a code for dwelling type, not a continuous measurement.
    data["MSSubClass"] = data["MSSubClass"].astype("string")
    data["TotalSF"] = (
        data["TotalBsmtSF"].fillna(0)
        + data["1stFlrSF"].fillna(0)
        + data["2ndFlrSF"].fillna(0)
    )
    data["TotalBathrooms"] = (
        data["FullBath"].fillna(0)
        + 0.5 * data["HalfBath"].fillna(0)
        + data["BsmtFullBath"].fillna(0)
        + 0.5 * data["BsmtHalfBath"].fillna(0)
    )
    data["TotalPorchSF"] = (
        data["OpenPorchSF"].fillna(0)
        + data["EnclosedPorch"].fillna(0)
        + data["3SsnPorch"].fillna(0)
        + data["ScreenPorch"].fillna(0)
        + data["WoodDeckSF"].fillna(0)
    )
    data["HouseAgeAtSale"] = data["YrSold"] - data["YearBuilt"]
    data["RemodelAgeAtSale"] = data["YrSold"] - data["YearRemodAdd"]
    data["IsRemodeled"] = (data["YearBuilt"] != data["YearRemodAdd"]).astype(int)
    data["HasGarage"] = (data["GarageArea"].fillna(0) > 0).astype(int)
    data["HasBasement"] = (data["TotalBsmtSF"].fillna(0) > 0).astype(int)
    data["HasFireplace"] = (data["Fireplaces"].fillna(0) > 0).astype(int)
    data["HasPool"] = (data["PoolArea"].fillna(0) > 0).astype(int)
    # Quality and usable space together are often more informative than either alone.
    data["OverallQualSq"] = data["OverallQual"] ** 2
    data["QualityLivingArea"] = data["OverallQual"] * data["GrLivArea"]
    data["QualityTotalSF"] = data["OverallQual"] * data["TotalSF"]
    data["GarageCapacityArea"] = data["GarageCars"].fillna(0) * data["GarageArea"].fillna(0)
    data["BathLivingArea"] = data["TotalBathrooms"] * data["GrLivArea"]
    for column, scores in ORDINAL_FEATURES.items():
        data[f"{column}Ordinal"] = data[column].map(scores).fillna(0)
    return data


def make_preprocessor(X: pd.DataFrame, *, scale_numeric: bool) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", RobustScaler()))

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(numeric_steps), numeric_features),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )


def make_xgboost_pipeline(X: pd.DataFrame) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", make_preprocessor(X, scale_numeric=False)),
            (
                "model",
                XGBRegressor(
                    objective="reg:squarederror",
                    n_estimators=3000,
                    learning_rate=0.02,
                    max_depth=3,
                    min_child_weight=1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_alpha=0.001,
                    reg_lambda=1.0,
                    random_state=RANDOM_STATE,
                    n_jobs=4,
                ),
            ),
        ]
    )


def log_skewed_numeric_features(
    X: pd.DataFrame, columns: list[str] | None = None
) -> tuple[pd.DataFrame, list[str]]:
    """Log-transform non-negative, strongly skewed values for the Lasso model."""
    transformed = X.copy()
    if columns is None:
        columns = []
        for column in transformed.select_dtypes(include=[np.number]).columns:
            values = transformed[column].dropna()
            if not values.empty and values.min() >= 0 and abs(values.skew()) > 0.75:
                columns.append(column)

    for column in columns:
        transformed[column] = np.log1p(transformed[column])
    return transformed, columns


def make_lasso_pipeline(X: pd.DataFrame) -> Pipeline:
    return Pipeline(
        [
            ("preprocessor", make_preprocessor(X, scale_numeric=True)),
            ("model", Lasso(alpha=0.0005, max_iter=30_000)),
        ]
    )


def make_gradient_boosting_pipeline(X: pd.DataFrame) -> Pipeline:
    """A robust tree model with errors that complement XGBoost and Lasso."""
    return Pipeline(
        [
            ("preprocessor", make_preprocessor(X, scale_numeric=False)),
            (
                "model",
                GradientBoostingRegressor(
                    n_estimators=1800,
                    learning_rate=0.03,
                    max_depth=3,
                    max_features="sqrt",
                    min_samples_leaf=10,
                    min_samples_split=10,
                    loss="huber",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def make_catboost_frame(X: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Prepare categorical values for CatBoost's native category support."""
    data = X.copy()
    categorical_features = data.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()
    for column in categorical_features:
        data[column] = data[column].fillna("Missing").astype(str)
    return data, categorical_features


def make_catboost_model() -> CatBoostRegressor:
    return CatBoostRegressor(
        loss_function="RMSE",
        iterations=500,
        learning_rate=0.05,
        depth=6,
        l2_leaf_reg=5,
        random_seed=RANDOM_STATE,
        verbose=False,
        thread_count=4,
        allow_writing_files=False,
    )


def catboost_oof_predictions(
    X: pd.DataFrame, y: pd.Series, cv: KFold
) -> np.ndarray:
    """CatBoost needs a small explicit CV loop for categorical feature metadata."""
    predictions = np.zeros(len(X))
    X_catboost, categorical_features = make_catboost_frame(X)
    for train_indices, validation_indices in cv.split(X_catboost):
        model = make_catboost_model()
        model.fit(
            X_catboost.iloc[train_indices],
            y.iloc[train_indices],
            cat_features=categorical_features,
        )
        predictions[validation_indices] = model.predict(
            X_catboost.iloc[validation_indices]
        )
    return predictions


def evaluate_models(X: pd.DataFrame, y: pd.Series, X_lasso: pd.DataFrame) -> None:
    """Report an out-of-fold score for each model and their blend."""
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    xgb_predictions = cross_val_predict(make_xgboost_pipeline(X), X, y, cv=cv)
    lasso_predictions = cross_val_predict(make_lasso_pipeline(X_lasso), X_lasso, y, cv=cv)
    gradient_boosting_predictions = cross_val_predict(
        make_gradient_boosting_pipeline(X), X, y, cv=cv
    )
    catboost_predictions = catboost_oof_predictions(X, y, cv)
    blended_predictions = (
        XGBOOST_WEIGHT * xgb_predictions
        + LASSO_WEIGHT * lasso_predictions
        + GRADIENT_BOOSTING_WEIGHT * gradient_boosting_predictions
        + CATBOOST_WEIGHT * catboost_predictions
    )

    print(f"XGBoost CV RMSE on log-price: {root_mean_squared_error(y, xgb_predictions):.6f}")
    print(f"Lasso CV RMSE on log-price: {root_mean_squared_error(y, lasso_predictions):.6f}")
    print(
        "Gradient Boosting CV RMSE on log-price: "
        f"{root_mean_squared_error(y, gradient_boosting_predictions):.6f}"
    )
    print(
        f"CatBoost CV RMSE on log-price: "
        f"{root_mean_squared_error(y, catboost_predictions):.6f}"
    )
    print(f"Blended CV RMSE on log-price: {root_mean_squared_error(y, blended_predictions):.6f}")


def train_and_submit(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    X_train_lasso: pd.DataFrame,
    X_test_lasso: pd.DataFrame,
    test_ids: pd.Series,
) -> None:
    xgb_model = make_xgboost_pipeline(X_train).fit(X_train, y_train)
    lasso_model = make_lasso_pipeline(X_train_lasso).fit(X_train_lasso, y_train)
    gradient_boosting_model = make_gradient_boosting_pipeline(X_train).fit(
        X_train, y_train
    )
    X_train_catboost, categorical_features = make_catboost_frame(X_train)
    X_test_catboost, _ = make_catboost_frame(X_test)
    catboost_model = make_catboost_model().fit(
        X_train_catboost, y_train, cat_features=categorical_features
    )

    log_predictions = (
        XGBOOST_WEIGHT * xgb_model.predict(X_test)
        + LASSO_WEIGHT * lasso_model.predict(X_test_lasso)
        + GRADIENT_BOOSTING_WEIGHT * gradient_boosting_model.predict(X_test)
        + CATBOOST_WEIGHT * catboost_model.predict(X_test_catboost)
    )
    submission = pd.DataFrame(
        {"Id": test_ids, "SalePrice": np.expm1(log_predictions)}
    )
    submission.to_csv(SUBMISSION_PATH, index=False)
    print(f"Saved blended predictions to {SUBMISSION_PATH}")
    print(submission.head())


if __name__ == "__main__":
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    X_train = add_house_features(train_df.drop(columns="SalePrice"))
    X_test = add_house_features(test_df)
    y_train = np.log1p(train_df["SalePrice"])

    X_train_lasso, skewed_columns = log_skewed_numeric_features(X_train)
    X_test_lasso, _ = log_skewed_numeric_features(X_test, skewed_columns)

    evaluate_models(X_train, y_train, X_train_lasso)
    train_and_submit(
        X_train,
        y_train,
        X_test,
        X_train_lasso,
        X_test_lasso,
        test_df["Id"],
    )
