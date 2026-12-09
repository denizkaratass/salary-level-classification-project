"""Train/test split, missing value imputation (MVI), encoding and scaling.

Every step is fitted on the TRAIN set only and then applied to the test set,
so no information from the test set leaks into the pipeline.
"""

import re

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config as cfg
from src import data_prep as dp


# ------------------------------------------------------------ split
def split_train_test(df: pd.DataFrame):
    """Stratified split on salary deciles so both sets share the distribution."""
    deciles = pd.qcut(df[cfg.TARGET_RAW], 10, labels=False)
    return train_test_split(
        df,
        test_size=cfg.TEST_SIZE,
        stratify=deciles,
        random_state=cfg.RANDOM_SEED,
    )


def add_target(train: pd.DataFrame, test: pd.DataFrame):
    """Salary -> Low / Medium / High with thresholds learned on train only."""
    thresholds = dp.salary_thresholds(train[cfg.TARGET_RAW])
    y_train = dp.salary_to_class(train[cfg.TARGET_RAW], thresholds)
    y_test = dp.salary_to_class(test[cfg.TARGET_RAW], thresholds)
    return y_train, y_test, thresholds


# ------------------------------------------------------------ MVI
class MissingValueImputer:
    """Impute mixed (categorical + numeric) data in a shared numeric space.

    'baseline': median for numeric columns, mode for categorical columns.
    'knn' / 'mice':
        1. ordinal categories -> integer codes (their order is meaningful)
        2. nominal categories -> one-hot columns (a missing answer gives NaN
           in every dummy of that feature)
        3. standardise, so KNN distances are not dominated by large numbers
        4. impute (KNNImputer or IterativeImputer = MICE)
        5. back to labels: ordinal codes are rounded, a nominal feature takes
           the dummy with the highest imputed value (like a vote)
    """

    def __init__(self, method: str = "mice", n_neighbors: int = 5):
        self.method = method
        self.n_neighbors = n_neighbors

    # -------------------------------------------------- label <-> numbers
    def _to_numeric(self, X):
        Z = X[cfg.NUMERIC_FEATURES + cfg.BINARY_FEATURES].astype(float)
        parts = [Z, ordinal_codes(X[list(cfg.ORDINAL_FEATURES)]).astype(float)]
        for col, cats in self.nominal_levels_.items():
            dummies = pd.DataFrame(
                {f"{col}={c}": (X[col] == c).astype(float) for c in cats},
                index=X.index,
            )
            dummies[X[col].isna()] = np.nan
            parts.append(dummies)
        return pd.concat(parts, axis=1)

    def _to_labels(self, Z, index):
        Z = pd.DataFrame(Z, columns=self.columns_, index=index)
        X = pd.DataFrame(index=index)
        for col in cfg.NUMERIC_FEATURES:
            X[col] = Z[col].clip(lower=0)
        for col in cfg.BINARY_FEATURES:
            X[col] = Z[col].round().clip(0, 1)
        for col, order in cfg.ORDINAL_FEATURES.items():
            codes = Z[col].round().clip(0, len(order) - 1).astype(int)
            X[col] = np.asarray(order, dtype=object)[codes]
        for col, cats in self.nominal_levels_.items():
            block = Z[[f"{col}={c}" for c in cats]].to_numpy()
            X[col] = np.asarray(cats, dtype=object)[block.argmax(axis=1)]
        return X[cfg.FEATURES]

    # -------------------------------------------------- sklearn-like API
    def fit(self, X: pd.DataFrame):
        if self.method == "baseline":
            self.imputer_ = ColumnTransformer(
                [
                    ("num", SimpleImputer(strategy="median"), cfg.NUMERIC_FEATURES),
                    (
                        "cat",
                        SimpleImputer(strategy="most_frequent"),
                        cfg.CATEGORICAL_FEATURES + cfg.BINARY_FEATURES,
                    ),
                ],
                verbose_feature_names_out=False,
            ).set_output(transform="pandas")
            self.imputer_.fit(X[cfg.FEATURES])
            return self

        self.nominal_levels_ = {
            col: sorted(X[col].dropna().unique()) for col in cfg.NOMINAL_FEATURES
        }
        Z = self._to_numeric(X)
        self.columns_ = Z.columns
        self.mean_ = Z.mean()
        self.std_ = Z.std().replace(0, 1)
        if self.method == "knn":
            self.imputer_ = KNNImputer(n_neighbors=self.n_neighbors)
        elif self.method == "mice":
            self.imputer_ = IterativeImputer(max_iter=15, random_state=cfg.RANDOM_SEED)
        else:
            raise ValueError(f"unknown method {self.method}")
        self.imputer_.fit((Z - self.mean_) / self.std_)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.method == "baseline":
            out = self.imputer_.transform(X[cfg.FEATURES])
            for col in cfg.NUMERIC_FEATURES + cfg.BINARY_FEATURES:
                out[col] = out[col].astype(float)
            return out[cfg.FEATURES]
        Zs = (self._to_numeric(X) - self.mean_) / self.std_
        filled = self.imputer_.transform(Zs)
        filled = filled * self.std_.to_numpy() + self.mean_.to_numpy()
        return self._to_labels(filled, X.index)

    def fit_transform(self, X):
        return self.fit(X).transform(X)


# ------------------------------------------------------------ encoding
def ordinal_codes(X: pd.DataFrame) -> pd.DataFrame:
    """Ordered categories -> 0..k-1 (keeps the natural order)."""
    X = X.copy()
    for col, order in cfg.ORDINAL_FEATURES.items():
        X[col] = X[col].map({c: i for i, c in enumerate(order)})
    return X


def _safe_name(feature: str, category) -> str:
    """One-hot column name without special characters (LightGBM needs this)."""
    clean = re.sub(r"[^0-9a-zA-Z]+", "_", str(category)).strip("_")
    return f"{feature}_{clean}"


def build_encoder() -> ColumnTransformer:
    """One-hot for nominal features, scaling for everything numeric."""
    scaled = list(cfg.ORDINAL_FEATURES) + cfg.NUMERIC_FEATURES
    return ColumnTransformer(
        [
            (
                "nominal",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    feature_name_combiner=_safe_name,
                ),
                cfg.NOMINAL_FEATURES,
            ),
            ("scaled", StandardScaler(), scaled),
            ("binary", "passthrough", cfg.BINARY_FEATURES),
        ],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def original_feature(encoded_name: str) -> str:
    """Map a one-hot column name back to its original feature."""
    for col in cfg.NOMINAL_FEATURES:
        if encoded_name.startswith(col + "_"):
            return col
    return encoded_name
