"""
train_weather_lr.py
Full preprocessing + training script for predicting Temperature (C) from weatherHistory.csv
Target: Temperature (C)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import pickle

DATA_PATH = "weatherHistory.csv"

def preprocess(df):
    df = df.copy()
    # datetime handling: find a column with 'date' in its name
    datetime_col = None
    for candidate in df.columns:
        if 'date' in candidate.lower():
            datetime_col = candidate
            break
    if datetime_col is not None:
        df[datetime_col] = pd.to_datetime(df[datetime_col], utc=True, errors='coerce')
        df['Hour'] = df[datetime_col].dt.hour
        df['Month'] = df[datetime_col].dt.month
        df['DayOfYear'] = df[datetime_col].dt.dayofyear
        df = df.drop(columns=[datetime_col])
    else:
        # fallback features if no date column found
        df['Hour'] = 0
        df['Month'] = 0
        df['DayOfYear'] = 0

    # handle common categorical columns
    if 'Precip Type' in df.columns:
        df['Precip Type'] = df['Precip Type'].fillna('none')

    # drop extremely long text or redundant columns if present
    for drop_col in ['Daily Summary', 'daily summary', 'DailySummary', 'Daily_Summary', 'Loud Cover']:
        if drop_col in df.columns:
            df = df.drop(columns=[drop_col])

    # drop constant columns (no variance)
    nunique = df.nunique()
    const_cols = nunique[nunique <= 1].index.tolist()
    for c in const_cols:
        if c in df.columns:
            df = df.drop(columns=[c])

    # one-hot encode small categorical columns if present
    cats_to_encode = [c for c in ['Precip Type', 'Summary'] if c in df.columns]
    if cats_to_encode:
        df = pd.get_dummies(df, columns=cats_to_encode, drop_first=True)

    # fill numeric NaNs with median
    num_cols = df.select_dtypes(include=[np.number]).columns
    for c in num_cols:
        if df[c].isnull().any():
            df[c] = df[c].fillna(df[c].median())

    # drop any leftover non-numeric columns (rare after encoding)
    nonnum = df.select_dtypes(exclude=[np.number]).columns.tolist()
    for c in nonnum:
        # keep Hour/Month/DayOfYear (they are numeric) — any other leftover text column is dropped
        df = df.drop(columns=[c])

    return df

def main():
    df = pd.read_csv(DATA_PATH)
    df_proc = preprocess(df)

    # Default target:
    target = "Temperature (C)"
    # If not present, try other temperature-like names or fallback
    if target not in df_proc.columns:
        # try to recover original column from raw df
        if target in df.columns:
            df_proc[target] = df[target]
        else:
            for c in df.columns:
                if 'temp' in c.lower():
                    target = c
                    df_proc[target] = df[c]
                    break

    if target not in df_proc.columns:
        raise RuntimeError(f"Target {target} not found in dataset columns: {df.columns.tolist()}")

    X = df_proc.drop(columns=[target])
    y = df_proc[target].astype(float)

    # train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # model training
    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    # evaluation
    y_pred = model.predict(X_test_scaled)
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("MAE:", mae)
    print("MSE:", mse)
    print("RMSE:", rmse)
    print("R2:", r2)

    # save model + scaler + features for later use
    with open('weather_lr_model.pkl', 'wb') as f:
        pickle.dump({'model': model, 'scaler': scaler, 'features': X.columns.tolist()}, f)
    print("Saved weather_lr_model.pkl")

if __name__ == "__main__":
    main()