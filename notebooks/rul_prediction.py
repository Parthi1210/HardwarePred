"""
Remaining Useful Life (RUL) Prediction
Convert binary classification to regression problem for time-to-failure prediction
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
from lightgbm import LGBMRegressor
import matplotlib.pyplot as plt
import seaborn as sns


def calculate_rul(df, failure_window_hours=500):
    """
    Calculate Remaining Useful Life (RUL) for each sample.
    
    RUL is the time remaining until failure, measured in hours.
    RUL = 0 at failure, increases backwards in time.
    
    Parameters:
    -----------
    df : DataFrame with timestamp, machine_id, and failure_flag columns
    failure_window_hours : Hours before failure to consider as "pre-failure"
    
    Returns:
    --------
    DataFrame with added 'rul' column
    """
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values(['machine_id', 'timestamp'])
    df['rul'] = np.nan
    
    for machine_id in df['machine_id'].unique():
        machine_data = df[df['machine_id'] == machine_id].copy()
        
        # Find failure times
        failures = machine_data[machine_data['failure_flag'] == 1]
        
        if len(failures) > 0:
            # Get first failure time
            failure_time = failures['timestamp'].min()
            
            # Calculate RUL for all samples
            machine_data['time_to_failure'] = (failure_time - machine_data['timestamp']).dt.total_seconds() / 3600
            
            # RUL is time to failure, capped at failure_window_hours
            machine_data['rul'] = np.clip(machine_data['time_to_failure'], 0, failure_window_hours)
            
            # Set RUL to 0 for samples after failure
            machine_data.loc[machine_data['timestamp'] > failure_time, 'rul'] = 0
            
            # Update main dataframe
            df.loc[df['machine_id'] == machine_id, 'rul'] = machine_data['rul'].values
        else:
            # No failure - set RUL to maximum
            df.loc[df['machine_id'] == machine_id, 'rul'] = failure_window_hours
    
    return df


def prepare_rul_data(df, asset_type='SMT'):
    """
    Prepare data for RUL prediction
    
    Parameters:
    -----------
    df : DataFrame with RUL calculated
    asset_type : 'SMT' or 'COOLING'
    
    Returns:
    --------
    X, y for regression
    """
    # Filter by asset type
    df_asset = df[df['asset_type'] == asset_type].copy()
    
    # Remove samples with missing RUL
    df_asset = df_asset.dropna(subset=['rul'])
    
    # Use your existing feature engineering
    # from predictive_maintenance_ml import engineer_features, get_leakage_free_features
    # df_fe = engineer_features(df_asset, asset_type)
    # feature_cols = get_leakage_free_features(df_fe, asset_type)
    
    # For now, use numeric columns (replace with your feature engineering)
    numeric_cols = df_asset.select_dtypes(include=[np.number]).columns.tolist()
    feature_cols = [col for col in numeric_cols if col not in ['failure_flag', 'rul', 'time_to_failure']]
    
    X = df_asset[feature_cols].fillna(0)
    y = df_asset['rul']
    
    return X, y, feature_cols


def train_rul_models(X_train, X_test, y_train, y_test):
    """
    Train multiple regression models for RUL prediction
    
    Returns:
    --------
    Dictionary of trained models and their predictions
    """
    models = {
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
        'XGBoost': xgb.XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        'LightGBM': LGBMRegressor(n_estimators=100, random_state=42, n_jobs=-1, verbose=-1)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        
        # Metrics
        train_mae = mean_absolute_error(y_train, y_pred_train)
        test_mae = mean_absolute_error(y_test, y_pred_test)
        train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
        test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
        train_r2 = r2_score(y_train, y_pred_train)
        test_r2 = r2_score(y_test, y_pred_test)
        
        results[name] = {
            'model': model,
            'train_mae': train_mae,
            'test_mae': test_mae,
            'train_rmse': train_rmse,
            'test_rmse': test_rmse,
            'train_r2': train_r2,
            'test_r2': test_r2,
            'y_pred_test': y_pred_test
        }
        
        print(f"  Test MAE: {test_mae:.2f} hours")
        print(f"  Test RMSE: {test_rmse:.2f} hours")
        print(f"  Test R²: {test_r2:.4f}\n")
    
    return results


def plot_rul_predictions(y_test, y_pred, model_name, sample_size=100):
    """Plot predicted vs actual RUL"""
    plt.figure(figsize=(12, 6))
    
    # Sample for visualization
    if len(y_test) > sample_size:
        indices = np.random.choice(len(y_test), sample_size, replace=False)
        y_test_sample = y_test.iloc[indices] if isinstance(y_test, pd.Series) else y_test[indices]
        y_pred_sample = y_pred[indices]
    else:
        y_test_sample = y_test
        y_pred_sample = y_pred
    
    plt.scatter(y_test_sample, y_pred_sample, alpha=0.5)
    plt.plot([y_test_sample.min(), y_test_sample.max()], 
             [y_test_sample.min(), y_test_sample.max()], 'r--', lw=2)
    plt.xlabel('Actual RUL (hours)')
    plt.ylabel('Predicted RUL (hours)')
    plt.title(f'{model_name} - RUL Prediction')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f'rul_prediction_{model_name.replace(" ", "_")}.png', dpi=300)
    plt.show()


def plot_rul_timeline(df, machine_id, model, feature_cols, scaler=None):
    """
    Plot RUL over time for a specific machine
    
    Parameters:
    -----------
    df : DataFrame with machine data
    machine_id : Machine ID to plot
    model : Trained RUL model
    feature_cols : List of feature column names
    scaler : Optional scaler (if features need scaling)
    """
    machine_data = df[df['machine_id'] == machine_id].copy()
    machine_data = machine_data.sort_values('timestamp')
    
    # Prepare features
    X = machine_data[feature_cols].fillna(0)
    if scaler:
        X_scaled = scaler.transform(X)
    else:
        X_scaled = X.values
    
    # Predict RUL
    rul_pred = model.predict(X_scaled)
    
    # Plot
    plt.figure(figsize=(14, 6))
    plt.plot(machine_data['timestamp'], machine_data['rul'], 'b-', label='Actual RUL', linewidth=2)
    plt.plot(machine_data['timestamp'], rul_pred, 'r--', label='Predicted RUL', linewidth=2)
    plt.axhline(y=0, color='k', linestyle=':', alpha=0.5, label='Failure')
    plt.xlabel('Timestamp')
    plt.ylabel('RUL (hours)')
    plt.title(f'RUL Prediction for {machine_id}')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(f'rul_timeline_{machine_id}.png', dpi=300)
    plt.show()


# Example usage:
"""
# Load data
df = pd.read_csv('enterprise_digital_twin_data.csv')

# Calculate RUL
df_rul = calculate_rul(df, failure_window_hours=500)

# Prepare data
X, y, feature_cols = prepare_rul_data(df_rul, asset_type='SMT')

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=None
)

# Scale features (if needed)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Train models
results = train_rul_models(X_train_scaled, X_test_scaled, y_train, y_test)

# Find best model
best_model_name = min(results.keys(), key=lambda x: results[x]['test_mae'])
best_model = results[best_model_name]['model']
print(f"Best model: {best_model_name}")

# Plot predictions
plot_rul_predictions(y_test, results[best_model_name]['y_pred_test'], best_model_name)

# Plot timeline for specific machine
plot_rul_timeline(df_rul, 'NPM-DX_01', best_model, feature_cols, scaler)
"""
