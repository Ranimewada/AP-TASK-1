# AP-TASK-1
# =========================================================
# DATA ACQUISITION, CLEANING & PREPARATION PIPELINE
# =========================================================

import pandas as pd
import numpy as np
import logging
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------
DATA_PATH = "dataset.csv"   # Path to dataset
TARGET_COLUMN = "target"    # Change to your target column
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# ---------------------------------------------------------
# 1. DATA ACQUISITION
# ---------------------------------------------------------
def load_data(path: str) -> pd.DataFrame:
    """
    Load dataset from CSV file.
    """
    try:
        df = pd.read_csv(path)
        logging.info("Dataset loaded successfully")
        return df
    except Exception as e:
        logging.error(f"Failed to load data: {e}")
        raise

# ---------------------------------------------------------
# 2. INITIAL DATA EXPLORATION
# ---------------------------------------------------------
def explore_data(df: pd.DataFrame) -> None:
    """
    Perform basic exploratory checks.
    """
    logging.info("Dataset Preview:\n%s", df.head())
    logging.info("Dataset Info:")
    logging.info(df.info())
    logging.info("Missing Values:\n%s", df.isnull().sum())
    logging.info("Statistical Summary:\n%s", df.describe(include="all"))

# ---------------------------------------------------------
# 3. DATA CLEANING
# ---------------------------------------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the dataset by handling missing values and duplicates.
    """
    # Remove duplicate rows
    df = df.drop_duplicates()

    # Handle missing values
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = df[col].fillna(df[col].mode()[0])
        else:
            df[col] = df[col].fillna(df[col].median())

    logging.info("Data cleaning completed")
    return df

# ---------------------------------------------------------
# 4. FEATURE ENGINEERING & ENCODING
# ---------------------------------------------------------
def preprocess_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical variables and prepare features.
    """
    categorical_cols = df.select_dtypes(include=["object"]).columns
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

    logging.info("Feature preprocessing completed")
    return df

# ---------------------------------------------------------
# 5. DATA SPLITTING & SCALING
# ---------------------------------------------------------
def prepare_final_data(df: pd.DataFrame):
    """
    Split data into train and test sets and scale features.
    """
    X = df.drop(TARGET_COLUMN, axis=1)
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    logging.info("Data splitting and scaling completed")

    return X_train, X_test, y_train, y_test

# ---------------------------------------------------------
# 6. MAIN PIPELINE EXECUTION
# ---------------------------------------------------------
def main():
    df = load_data(DATA_PATH)
    explore_data(df)
    df = clean_data(df)
    df = preprocess_features(df)
    X_train, X_test, y_train, y_test = prepare_final_data(df)

    logging.info("Data pipeline executed successfully")
    logging.info(f"Training set shape: {X_train.shape}")
    logging.info(f"Test set shape: {X_test.shape}")

if __name__ == "__main__":
    main()
