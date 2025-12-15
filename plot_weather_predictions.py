# plot_weather_predictions.py
"""
Standalone plotting helper for weather linear-regression model.
Requires:
 - weatherHistory.csv  (original dataset)
 - weather_lr_model.pkl (saved dict with keys: 'model', 'scaler', 'features')
This script will NOT change the trained model or training algorithm.
"""

import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from matplotlib import pyplot as plt

MODEL_PATH = "weather_lr_model.pkl"
CSV_PATH = "weatherHistory.csv"

# --- PREPROCESS FUNCTION (must match training preprocessing: kept minimal so it matches features) ---
def preprocess_for_plot(df):
    df = df.copy()
    # find datetime column and extract features (same logic used during training)
    datetime_col = None
    for c in df.columns:
        if 'date' in c.lower():
            datetime_col = c
            break
    if datetime_col is not None:
        df[datetime_col] = pd.to_datetime(df[datetime_col], utc=True, errors='coerce')
        df['Hour'] = df[datetime_col].dt.hour
        df['Month'] = df[datetime_col].dt.month
        df['DayOfYear'] = df[datetime_col].dt.dayofyear
        df = df.drop(columns=[datetime_col])
    else:
        df['Hour'] = 0; df['Month'] = 0; df['DayOfYear'] = 0

    # fill and encode same categorical columns used at training time
    if 'Precip Type' in df.columns:
        df['Precip Type'] = df['Precip Type'].fillna('none')

    # drop long text columns likely dropped in training
    for drop_col in ['Daily Summary','daily summary','DailySummary','Daily_Summary','Loud Cover']:
        if drop_col in df.columns:
            df = df.drop(columns=[drop_col])

    # one-hot encode 'Precip Type' and 'Summary' if present
    cats = [c for c in ['Precip Type','Summary'] if c in df.columns]
    if cats:
        df = pd.get_dummies(df, columns=cats, drop_first=True)

    # numeric NaNs -> median
    num_cols = df.select_dtypes(include=[np.number]).columns
    for c in num_cols:
        if df[c].isnull().any():
            df[c] = df[c].fillna(df[c].median())

    # drop any remaining non-numeric columns (should not be necessary if training used same function)
    nonnum = df.select_dtypes(exclude=[np.number]).columns.tolist()
    for c in nonnum:
        df = df.drop(columns=[c])

    return df

# --- UTILS: align dataframe to saved features ---
def align_features(df, features):
    # If model was trained with one-hot encoding, the saved 'features' list is authoritative.
    # We will add any missing columns with zeros and drop extras.
    df_features = df.copy()
    for f in features:
        if f not in df_features.columns:
            df_features[f] = 0.0
    # drop columns not in features
    extras = [c for c in df_features.columns if c not in features]
    if extras:
        df_features = df_features.drop(columns=extras)
    # ensure correct column order
    df_features = df_features[features]
    return df_features

# --- Main ---
def main():
    # load saved model
    with open(MODEL_PATH, "rb") as f:
        data = pickle.load(f)
    model = data.get('model')
    scaler = data.get('scaler')
    features = data.get('features')

    if model is None or scaler is None or features is None:
        raise RuntimeError("weather_lr_model.pkl must contain 'model','scaler','features'")

    # load and preprocess CSV
    df_raw = pd.read_csv(CSV_PATH)
    df_proc = preprocess_for_plot(df_raw)

    # identify target column (same as training)
    target_col = "Temperature (C)"
    if target_col not in df_proc.columns and target_col in df_raw.columns:
        df_proc[target_col] = df_raw[target_col]

    if target_col not in df_proc.columns:
        raise RuntimeError(f"Target '{target_col}' not found in dataset.")

    # align to expected features and prepare X,y
    X_all = align_features(df_proc.drop(columns=[target_col]), features)
    y_all = df_proc[target_col].astype(float)

    # Option 1: Predict on entire dataset (you can change to a train/test split if you want)
    X_scaled = scaler.transform(X_all)  # scaler from training
    y_pred_all = model.predict(X_scaled)

    # Option 2: If you prefer a test split like training, uncomment these lines instead:
    # X_train, X_test, y_train, y_test = train_test_split(X_all, y_all, test_size=0.2, random_state=42)
    # X_scaled = scaler.transform(X_test)
    # y_pred_all = model.predict(X_scaled)
    # y_all = y_test.reset_index(drop=True)

    # For plotting, to avoid overloaded plots, we select first N points (or you can sample randomly)
    N = 1000
    idx = np.arange(len(y_all))
    if len(idx) > N:
        idx = idx[:N]
    actual = np.array(y_all)[idx]
    predicted = np.array(y_pred_all)[idx]
    residuals = actual - predicted

    # -------- Plot 1: Actual vs Predicted scatter (with 1:1 diagonal) --------
    plt.figure(figsize=(8,6))
    plt.scatter(actual, predicted, alpha=0.6)
    # plot diagonal line (best possible prediction)
    lims = [min(min(actual), min(predicted)), max(max(actual), max(predicted))]
    plt.plot(lims, lims)
    plt.xlabel("Actual Temperature (C)")
    plt.ylabel("Predicted Temperature (C)")
    plt.title("Actual vs Predicted Temperature")
    plt.tight_layout()
    plt.show()

    # -------- Plot 2: Residuals scatter vs Actual --------
    plt.figure(figsize=(8,4))
    plt.scatter(actual, residuals, alpha=0.6)
    plt.axhline(0, linewidth=1)
    plt.xlabel("Actual Temperature (C)")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.title("Residuals vs Actual Temperature")
    plt.tight_layout()
    plt.show()

    # -------- Plot 3: Residuals histogram --------
    plt.figure(figsize=(8,4))
    plt.hist(residuals, bins=60)
    plt.xlabel("Residual (Actual - Predicted)")
    plt.ylabel("Count")
    plt.title("Residuals Distribution")
    plt.tight_layout()
    plt.show()

    # -------- Optional: time-series comparison for first M rows (if you have datetime) --------
    # If your original CSV had a datetime column, try to get it for plotting time-series:
    time_col = None
    for c in df_raw.columns:
        if 'date' in c.lower():
            time_col = c
            break
    if time_col is not None:
        # reconstruct timestamps for the plotted indices (if available)
        timestamps = pd.to_datetime(df_raw[time_col], utc=True, errors='coerce')
        # plot first M timestamps (limit M for clarity)
        M = 300
        ts_idx = np.arange(min(M, len(timestamps)))
        plt.figure(figsize=(10,4))
        plt.plot(timestamps.iloc[ts_idx], y_pred_all[:len(timestamps)][ts_idx], label="Predicted")
        plt.plot(timestamps.iloc[ts_idx], y_all.iloc[ts_idx], label="Actual")
        plt.legend()
        plt.xlabel("Time")
        plt.ylabel("Temperature (C)")
        plt.title("Actual vs Predicted Temperature Over Time (first rows)")
        plt.tight_layout()
        plt.show()

    print("Done plotting. To change number of points, edit N in the script or sample differently.")

if __name__ == "__main__":
    main()
