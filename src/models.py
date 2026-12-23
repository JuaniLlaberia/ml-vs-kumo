from typing import Any

import numpy as np
import pandas as pd
import sdm
import torch
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from xgboost import XGBClassifier, XGBRegressor

MODELS = [
    "linear",
    "random_forest",
    "xgboost",
    "lightgbm_default",
    "lightgbm",
    "kumo_small",
    "kumo_large",
]

SEARCH_SPACES = {
    "linear": {
        "strength": [0.001, 0.01, 0.1, 1, 10, 100],
    },
    "random_forest": {
        "n_estimators": [200, 500],
        "max_depth": [None, 5, 10, 20],
        "min_samples_leaf": [1, 2, 5, 10, 20],
        "max_features": ["sqrt", 0.3, 0.6, 1.0],
    },
    "xgboost": {
        "n_estimators": [100, 300, 600, 1000],
        "learning_rate": [0.01, 0.03, 0.1, 0.2],
        "max_depth": [3, 5, 7, 9],
        "min_child_weight": [1, 5, 20],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "reg_lambda": [0.1, 1, 10],
    },
    "lightgbm": {
        "n_estimators": [100, 300, 600, 1000],
        "learning_rate": [0.01, 0.03, 0.1, 0.2],
        "num_leaves": [7, 15, 31, 63],
        "min_child_samples": [5, 20, 50],
        "subsample": [0.6, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.8, 1.0],
        "reg_lambda": [0, 1, 10],
    },
}

class Kumo:
    """
    Kumo Tabular model.

    Args:
        size: Model size, "small" or "large".
        task: "binary", "multiclass" or "regression".
        seed: Seed of the model.
        num_estimators: Number of predictions that are averaged.
    """

    def __init__(self, size: str, task: str, seed: int = 0, num_estimators: int = 8) -> None:
        self.is_regression = task == "regression"
        self.seed = seed
        self.num_estimators = num_estimators
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = sdm.models.KumoTabular(
            task="regression" if self.is_regression else "classification",
            size=size,
            device=self.device,
        )

    def _to_table(self, X: pd.DataFrame) -> sdm.TableTensor:
        """
        Convert a DataFrame to a table tensor.

        Args:
            X: Data to convert.

        Returns:
            Converted data.
        """
        stypes = {
            col: "categorical" if isinstance(X[col].dtype, pd.CategoricalDtype) else "numerical"
            for col in X.columns
        }

        return sdm.TableTensor.from_pandas(X, stypes=stypes, device=self.device)

    def _autocast(self) -> torch.amp.autocast:
        """
        Use half precision when running on GPU.

        Returns:
            Context where the model runs.
        """

        return torch.amp.autocast(self.device, dtype=torch.float16, enabled=self.device == "cuda")

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "Kumo":
        """
        Read the labeled rows and keep them as context.

        Args:
            X: Features.
            y: Target.

        Returns:
            The fitted model.
        """
        target = y.to_frame("target")
        if not self.is_regression:
            target = target.astype("category")

        torch.manual_seed(self.seed)
        with torch.inference_mode(), self._autocast():
            self.model.fit(
                self._to_table(X),
                self._to_table(target),
                num_estimators=self.num_estimators,
            )

        if self.device == "cuda":
            torch.cuda.synchronize()

        return self

    def _predict_table(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Run the model on new rows.

        Args:
            X: Features.

        Returns:
            One column per class, or one per quantile in regression.
        """
        with torch.inference_mode(), self._autocast():
            pred = self.model.predict(self._to_table(X))

        return pred.to_pandas().astype("float64")

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict the values of a regression task.

        Args:
            X: Features.

        Returns:
            Mean of the predicted quantiles of each row.
        """

        return self._predict_table(X).mean(axis=1).to_numpy()

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Predict the probability of each class.

        Args:
            X: Features.

        Returns:
            Probabilities with shape (rows, classes), in class order.
        """
        proba = self._predict_table(X)
        proba = proba[sorted(proba.columns, key=int)].to_numpy()

        return proba / proba.sum(axis=1, keepdims=True)

def get_model(name: str, task: str, seed: int = 0, params: dict[str, Any] | None = None) -> Any:
    """
    Create a model.

    Args:
        name: One of the names in MODELS.
        task: "binary", "multiclass" or "regression".
        seed: Seed of the model.
        params: Settings of the model. If None, uses the defaults.

    Returns:
        Model with fit, and predict or predict_proba.
    """
    params = params or {}
    is_regression = task == "regression"
    categorical = make_column_selector(dtype_include="category")
    numerical = make_column_selector(dtype_exclude="category")

    if name in ("kumo_small", "kumo_large"):
        return Kumo(name.removeprefix("kumo_"), task, seed)

    if name == "linear":
        strength = params.get("strength", 1)
        encoder = make_column_transformer(
            (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numerical),
            (OneHotEncoder(handle_unknown="ignore"), categorical),
        )
        linear = Ridge(alpha=strength) if is_regression else LogisticRegression(C=1 / strength, max_iter=2000)

        return make_pipeline(encoder, linear)

    if name == "random_forest":
        encoder = make_column_transformer(
            (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), categorical),
            remainder="passthrough",
        )
        forest = RandomForestRegressor if is_regression else RandomForestClassifier

        return make_pipeline(encoder, forest(random_state=seed, n_jobs=-1, **params))

    if name == "xgboost":
        xgboost = XGBRegressor if is_regression else XGBClassifier

        return xgboost(random_state=seed, enable_categorical=True, **params)

    if name in ("lightgbm", "lightgbm_default"):
        lightgbm = LGBMRegressor if is_regression else LGBMClassifier

        # subsample is ignored if subsample_freq is 0
        return lightgbm(random_state=seed, subsample_freq=1, verbose=-1, **params)

    raise ValueError(f"Unknown model: {name}")

def predict(model: Any, X: pd.DataFrame, task: str) -> np.ndarray:
    """
    Predict values or probabilities, depending on the task.

    Args:
        model: Fitted model.
        X: Features.
        task: "binary", "multiclass" or "regression".

    Returns:
        Values in regression, or probabilities with shape (rows, classes).
    """

    return model.predict(X) if task == "regression" else model.predict_proba(X)
