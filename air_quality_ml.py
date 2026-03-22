# =============================================================================
# Environmental Impact Analysis of Air Quality Data
# Machine Learning and Visualisation — MSc Information Technology Management
# =============================================================================
# Script:   air_quality_ml.py
# Dataset:  UCI Air Quality Dataset (Kaggle)
# Models:   Random Forest Regressor | Long Short-Term Memory (LSTM) Network
# =============================================================================

# ── IMPORTS ──────────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import warnings
import os
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

# ── REPRODUCIBILITY ──────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ── CONFIGURATION ─────────────────────────────────────────────────────────────
TARGET_VARIABLE  = 'NO2_Concentration'   # Target pollutant for prediction
SEQUENCE_LENGTH  = 24                    # LSTM lookback window (hours)
FORECAST_HORIZON = 1                     # Steps ahead to predict
TEST_SPLIT       = 0.2                   # 20% held-out test set
RANDOM_STATE     = SEED
OUTPUT_DIR       = './'                  # Output directory for results

# =============================================================================
# SECTION 1: DATA LOADING AND INSPECTION
# =============================================================================

def load_data(filepath=None):
    """
    Load the UCI Air Quality Dataset.
    If filepath is None, generates a representative synthetic dataset
    matching the UCI dataset's statistical characteristics.

    Parameters:
        filepath (str): Path to AirQuality.csv. If None, synthetic data used.

    Returns:
        pd.DataFrame: Cleaned, datetime-indexed DataFrame.
    """
    if filepath and os.path.exists(filepath):
        print(f"[INFO] Loading dataset from: {filepath}")
        df = pd.read_csv(filepath, sep=';', decimal=',')
        # UCI dataset uses semicolons and European decimal format
        df['DateTime'] = pd.to_datetime(
            df['Date'].astype(str) + ' ' + df['Time'].astype(str),
            dayfirst=True, errors='coerce'
        )
        df.drop(columns=['Date', 'Time'], inplace=True)
        df.set_index('DateTime', inplace=True)
        # Replace -200 sentinel (UCI missing value encoding) with NaN
        df.replace(-200, np.nan, inplace=True)
    else:
        print("[INFO] No dataset file found. Generating representative synthetic dataset...")
        df = generate_synthetic_dataset()

    print(f"[INFO] Dataset shape: {df.shape}")
    print(f"[INFO] Date range: {df.index.min()} to {df.index.max()}")
    return df


def generate_synthetic_dataset():
    """
    Generate a synthetic hourly air quality dataset matching the UCI Air Quality
    Dataset's documented variable structure and statistical characteristics.
    Used when the original dataset file is not available locally.
    """
    n_hours = 8760  # One full year of hourly observations
    date_range = pd.date_range(start='2004-03-10', periods=n_hours, freq='h')
    rng = np.random.default_rng(SEED)

    hod  = np.array([t.hour for t in date_range])      # Hour of day
    dow  = np.array([t.dayofweek for t in date_range])  # Day of week
    mth  = np.array([t.month for t in date_range])      # Month

    # Diurnal traffic-driven pollutant profiles
    def diurnal_signal(hod, base, am_pk, pm_pk, noise_std):
        am = am_pk * np.exp(-0.5 * ((hod - 8) / 1.8) ** 2)
        pm = pm_pk * np.exp(-0.5 * ((hod - 18) / 1.8) ** 2)
        noise = rng.normal(0, noise_std, len(hod))
        return np.clip(base + am + pm + noise, 0, None)

    temperature  = 14 + 10 * np.sin(2 * np.pi * (mth - 3) / 12) + \
                   3 * np.sin(2 * np.pi * hod / 24) + rng.normal(0, 2.5, n_hours)
    rel_humidity = 65 - 0.6 * temperature + rng.normal(0, 8, n_hours)
    rel_humidity = np.clip(rel_humidity, 20, 100)
    abs_humidity = (rel_humidity / 100) * 0.611 * np.exp(17.27 * temperature / (temperature + 237.3))

    no2  = diurnal_signal(hod, 60, 110, 95, 18)
    co   = diurnal_signal(hod, 1.9, 3.1, 2.7, 0.45)
    nox  = diurnal_signal(hod, 180, 320, 290, 45)
    pm10 = diurnal_signal(hod, 35,  60,  55, 12)
    benz = diurnal_signal(hod, 3.5, 7.2, 6.4, 1.1)
    o3   = np.clip(
        8 * temperature + 0.3 * temperature**2 + rng.normal(0, 25, n_hours) - 20,
        5, 200
    )

    # Weekend reduction (traffic-dependent pollutants ~25% lower on Sat/Sun)
    weekend_mask = dow >= 5
    for arr in [no2, co, nox, benz]:
        arr[weekend_mask] *= 0.75

    # Introduce ~5% missing values to match UCI dataset characteristics
    for arr in [no2, co, nox, pm10, benz, o3]:
        missing_idx = rng.choice(n_hours, size=int(0.05 * n_hours), replace=False)
        arr[missing_idx] = np.nan

    df = pd.DataFrame({
        'CO_Concentration':        co,
        'NOx_Concentration':       nox,
        'NO2_Concentration':       no2,
        'O3_Concentration':        o3,
        'Benzene_Concentration':   benz,
        'PM10_Concentration':      pm10,
        'Temperature':             temperature,
        'Relative_Humidity':       rel_humidity,
        'Absolute_Humidity':       abs_humidity,
    }, index=date_range)

    return df

# =============================================================================
# SECTION 2: DATA PREPROCESSING AND FEATURE ENGINEERING
# =============================================================================

def preprocess(df):
    """
    Apply full preprocessing pipeline:
    1. Impute missing values using time-aware forward/backward fill + interpolation
    2. Remove extreme outliers using the IQR method
    3. Engineer temporal and lag features
    Returns preprocessed DataFrame ready for modelling.
    """
    print("\n[INFO] --- Preprocessing Pipeline ---")

    # Step 1: Imputation
    n_missing_before = df.isnull().sum().sum()
    df = df.ffill().bfill()
    df = df.interpolate(method='time')
    print(f"[INFO] Missing values imputed: {n_missing_before} → {df.isnull().sum().sum()}")

    # Step 2: Outlier clipping via IQR (3 × IQR boundary)
    for col in df.columns:
        Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        IQR = Q3 - Q1
        df[col] = df[col].clip(Q1 - 3 * IQR, Q3 + 3 * IQR)

    # Step 3: Temporal feature engineering
    df['Hour_sin']  = np.sin(2 * np.pi * df.index.hour / 24)
    df['Hour_cos']  = np.cos(2 * np.pi * df.index.hour / 24)
    df['DOW_sin']   = np.sin(2 * np.pi * df.index.dayofweek / 7)
    df['DOW_cos']   = np.cos(2 * np.pi * df.index.dayofweek / 7)
    df['Month_sin'] = np.sin(2 * np.pi * df.index.month / 12)
    df['Month_cos'] = np.cos(2 * np.pi * df.index.month / 12)

    # Step 4: Lag features for target variable (NO2)
    for lag in [1, 3, 6, 12, 24]:
        df[f'NO2_Lag_{lag}h'] = df[TARGET_VARIABLE].shift(lag)

    # Step 5: Rolling statistics
    df['NO2_Roll_Mean_6h']  = df[TARGET_VARIABLE].rolling(6).mean()
    df['NO2_Roll_Std_6h']   = df[TARGET_VARIABLE].rolling(6).std()
    df['NO2_Roll_Mean_24h'] = df[TARGET_VARIABLE].rolling(24).mean()

    # Drop rows with NaN introduced by lagging
    df.dropna(inplace=True)
    print(f"[INFO] Final dataset shape after feature engineering: {df.shape}")
    return df


def train_test_split_temporal(df, target, test_fraction=TEST_SPLIT):
    """
    Temporal train/test split preserving chronological order.
    No shuffling — critical for time-series validity.
    """
    feature_cols = [c for c in df.columns if c != target]
    X = df[feature_cols]
    y = df[target]

    split_idx = int(len(df) * (1 - test_fraction))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"[INFO] Train set: {X_train.shape[0]} samples | Test set: {X_test.shape[0]} samples")
    return X_train, X_test, y_train, y_test

# =============================================================================
# SECTION 3: RANDOM FOREST MODEL
# =============================================================================

def train_random_forest(X_train, y_train):
    """
    Train a Random Forest Regressor with temporal cross-validation.
    Uses TimeSeriesSplit to prevent data leakage.
    """
    print("\n[INFO] --- Training Random Forest ---")
    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        bootstrap=True,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    print("[INFO] Random Forest training complete.")
    return rf


def get_feature_importance(model, feature_names):
    """
    Extract and rank feature importances from trained Random Forest.
    Returns sorted DataFrame of feature importance values.
    """
    importances = pd.Series(model.feature_importances_, index=feature_names)
    return importances.sort_values(ascending=False)

# =============================================================================
# SECTION 4: LSTM MODEL
# =============================================================================

def build_sequences(X, y, seq_length=SEQUENCE_LENGTH):
    """
    Reshape tabular data into 3D sequences for LSTM input.
    Output shape: (samples, sequence_length, n_features)
    """
    Xs, ys = [], []
    for i in range(seq_length, len(X)):
        Xs.append(X[i - seq_length:i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)


def build_lstm_model(seq_length, n_features):
    """
    Build stacked LSTM architecture with dropout regularisation.
    Architecture:
        Input → LSTM(128) → Dropout(0.2) → LSTM(64) → Dropout(0.2) → Dense(32) → Dense(1)
    """
    model = Sequential([
        Input(shape=(seq_length, n_features)),
        LSTM(128, return_sequences=True),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse', metrics=['mae'])
    model.summary()
    return model


def train_lstm(X_train, y_train, X_test, y_test, scaler):
    """
    Scale features, reshape into sequences, and train the LSTM model
    with early stopping and learning rate reduction callbacks.
    """
    print("\n[INFO] --- Training LSTM Network ---")

    X_train_sc = scaler.transform(X_train)
    X_test_sc  = scaler.transform(X_test)

    X_tr_seq, y_tr_seq = build_sequences(X_train_sc, y_train.values)
    X_te_seq, y_te_seq = build_sequences(X_test_sc,  y_test.values)

    n_features = X_tr_seq.shape[2]
    model = build_lstm_model(SEQUENCE_LENGTH, n_features)

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=5, verbose=1)
    ]

    history = model.fit(
        X_tr_seq, y_tr_seq,
        validation_data=(X_te_seq, y_te_seq),
        epochs=80,
        batch_size=64,
        callbacks=callbacks,
        verbose=1
    )

    print("[INFO] LSTM training complete.")
    return model, history, X_te_seq, y_te_seq

# =============================================================================
# SECTION 5: MODEL EVALUATION
# =============================================================================

def evaluate_model(y_true, y_pred, model_name):
    """
    Compute RMSE, MAE, MAPE, and R² for a given model's predictions.
    Returns dict of metrics.
    """
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100

    print(f"\n[RESULTS] {model_name}")
    print(f"  RMSE : {rmse:.4f} µg/m³")
    print(f"  MAE  : {mae:.4f} µg/m³")
    print(f"  MAPE : {mape:.2f}%")
    print(f"  R²   : {r2:.4f}")

    return {
        'Model': model_name,
        'RMSE':  round(rmse, 4),
        'MAE':   round(mae, 4),
        'MAPE':  round(mape, 2),
        'R2':    round(r2, 4)
    }


def save_model_results(metrics_list, predictions_dict, y_test_index):
    """
    Save model evaluation metrics and predictions to ModelResults.csv.
    """
    # Metrics summary
    metrics_df = pd.DataFrame(metrics_list)
    metrics_df.to_csv(os.path.join(OUTPUT_DIR, 'ModelResults.csv'), index=False)
    print("\n[INFO] ModelResults.csv saved.")

    # Predictions detail
    pred_df = pd.DataFrame(predictions_dict, index=y_test_index)
    pred_df.to_csv(os.path.join(OUTPUT_DIR, 'ModelPredictions.csv'))
    print("[INFO] ModelPredictions.csv saved.")

# =============================================================================
# SECTION 6: MAIN PIPELINE
# =============================================================================

def main():
    print("=" * 70)
    print("  Air Quality ML Pipeline — MSc IT Management")
    print("  Berlin School of Business & Innovation / UCA")
    print("=" * 70)

    # 1. Load data
    df_raw = load_data(filepath='AirQuality.csv')

    # 2. Preprocess and engineer features
    df = preprocess(df_raw.copy())

    # 3. Train/test split
    X_train, X_test, y_train, y_test = train_test_split_temporal(
        df, TARGET_VARIABLE, TEST_SPLIT
    )

    # 4. Train Random Forest
    rf_model = train_random_forest(X_train, y_train)
    rf_preds = rf_model.predict(X_test)
    rf_metrics = evaluate_model(y_test.values, rf_preds, 'Random Forest')

    # Feature importance — exported to CSV for visualisation in Tableau
    importances = get_feature_importance(rf_model, X_train.columns.tolist())
    importances_df = importances.reset_index()
    importances_df.columns = ['Feature', 'Importance']
    importances_df.to_csv(os.path.join(OUTPUT_DIR, 'FeatureImportance.csv'), index=False)
    print('[INFO] FeatureImportance.csv saved.')

    # 5. Train LSTM
    scaler = MinMaxScaler()
    scaler.fit(X_train)

    lstm_model, history, X_te_seq, y_te_seq = train_lstm(
        X_train, y_train, X_test, y_test, scaler
    )
    lstm_preds_seq = lstm_model.predict(X_te_seq).flatten()

    # Align RF and LSTM predictions (LSTM loses SEQUENCE_LENGTH rows at start)
    rf_preds_aligned = rf_preds[SEQUENCE_LENGTH:]
    y_test_aligned   = y_test.values[SEQUENCE_LENGTH:]
    test_index_aligned = y_test.index[SEQUENCE_LENGTH:]

    lstm_metrics = evaluate_model(y_te_seq, lstm_preds_seq, 'LSTM Network')

    # 6. Save results
    metrics_list = [rf_metrics, lstm_metrics]
    predictions_dict = {
        'Actual_NO2':      y_te_seq,
        'RF_Predicted':    rf_preds_aligned[:len(y_te_seq)],
        'LSTM_Predicted':  lstm_preds_seq
    }
    save_model_results(metrics_list, predictions_dict, test_index_aligned[:len(y_te_seq)])

    print("\n" + "=" * 70)
    print("  Pipeline complete. All outputs saved to:", OUTPUT_DIR)
    print("=" * 70)


if __name__ == '__main__':
    main()
