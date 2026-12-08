from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


def load_raw(path=DATA_PATH):
    return pd.read_csv(path)


def clean(df):
    df = df.copy()
    df = df.drop(columns=["customerID"])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df


def load_and_split(path=DATA_PATH, val_size=0.2, test_size=0.2):
    """Retourne X_train, X_val, X_test, y_train, y_val, y_test (60/20/20)."""
    df = clean(load_raw(path))
    y = df["Churn"]
    X = df.drop(columns=["Churn"])
    X = pd.get_dummies(X, drop_first=True, dtype=float)
    X = X.astype(float)

    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )
    val_ratio = val_size / (1 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_ratio, stratify=y_tmp, random_state=RANDOM_STATE
    )

    num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    scaler = StandardScaler().fit(X_train[num_cols])
    for part in (X_train, X_val, X_test):
        part.loc[:, num_cols] = scaler.transform(part[num_cols])

    return X_train, X_val, X_test, y_train, y_val, y_test


if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split()
    print("Train:", X_train.shape, "Val:", X_val.shape, "Test:", X_test.shape)