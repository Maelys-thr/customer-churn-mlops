import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import DATA_PATH, ID_COLUMN, RANDOM_STATE, TARGET, TEST_SIZE, VAL_SIZE

NUMERICAL_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


def load_data(path=DATA_PATH):
    return pd.read_csv(path)


def clean_data(df):
    df = df.copy()

    df = df.drop(columns=[ID_COLUMN])

    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    missing = df["TotalCharges"].isna()
    assert (df.loc[missing, "tenure"] == 0).all(), "valeur manquante inattendue dans TotalCharges"
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    df["tenure"] = df["tenure"].astype(float)
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    df[TARGET] = df[TARGET].map({"No": 0, "Yes": 1}).astype(int)

    assert df.isna().sum().sum() == 0, "il reste des valeurs manquantes"
    return df


def split_data(df):
    X = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_temp, X_test, y_temp, y_test = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=VAL_SIZE / (1 - TEST_SIZE), stratify=y_temp, random_state=RANDOM_STATE
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERICAL_FEATURES),
            ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def get_datasets():
    df = clean_data(load_data())
    return split_data(df)
