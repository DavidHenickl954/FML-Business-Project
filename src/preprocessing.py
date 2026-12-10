# preprocessing.py

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer

UNKNOWN_COLUMNS = [
    "workclass",
    "occupation",
    "native-country",
]

def load_data(filepath: str):
    return pd.read_csv(filepath)


def split_features_target(df, target_col="income"):
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


def create_preprocessor(X):
    categorical_cols = X.select_dtypes(include=["object"]).columns
    numerical_cols = X.select_dtypes(exclude=["object"]).columns

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("num", StandardScaler(), numerical_cols),
        ]
    )

    return preprocessor


def train_test(X, y, test_size=0.2, random_state=42):
    return train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

def remove_duplicates(df):
    return df.drop_duplicates().reset_index(drop=True)


def replace_unknowns(df):

    df = df.copy()

    for col in UNKNOWN_COLUMNS:
        if col in df.columns:
            df[col] = df[col].replace("?", "Unknown")

    return df


def remove_institute(df):

    if "institute" in df.columns:
        return df.drop(columns=["institute"])

    return df


def log_transform(df):

    df = df.copy()

    for col in ["capital-gain", "capital-loss"]:

        if col in df.columns:
            df[col] = np.log1p(df[col])

    return df

def encode_income(df):

    df = df.copy()

    df["income"] = (
        df["income"]
        .astype(str)
        .str.strip()
        .map({
            "<=50K": 0,
            ">50K": 1,
            "<=50K.": 0,
            ">50K.": 1,
        })
    )

    return df