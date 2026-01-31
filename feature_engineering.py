"""
Feature engineering utilities for Predictive Maintenance
Extracted from predictive_maintenance_ml.ipynb for use in standalone scripts.
"""

import pandas as pd
import numpy as np


def engineer_features(df_input, asset_name):
    """Apply feature engineering to a dataset."""
    df_fe = df_input.copy()

    # Convert timestamp to datetime if not already
    if 'timestamp' in df_fe.columns:
        if df_fe['timestamp'].dtype == 'object':
            df_fe['timestamp'] = pd.to_datetime(df_fe['timestamp'])
        df_fe = df_fe.sort_values(['machine_id', 'timestamp']).reset_index(drop=True)

    original_cols = len(df_fe.columns)

    # Define sensors based on asset type
    if 'SMT' in asset_name.upper():
        sensor_features = ['vacuum_pressure_kpa', 'vibration_g_rms', 'motor_rpm',
                          'power_consumption_kw', 'power_factor']
    else:  # Cooling
        sensor_features = ['coolant_flow_lpm', 'gpu_temp_celsius', 'pump_rpm',
                          'diff_pressure_psi', 'power_consumption_kw']

    sensor_features = [f for f in sensor_features if f in df_fe.columns]

    # Rolling window features
    windows = [10, 50, 100]
    for feature in sensor_features:
        for window in windows:
            df_fe[f'{feature}_rolling_mean_{window}'] = df_fe.groupby('machine_id')[feature].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )
            df_fe[f'{feature}_rolling_std_{window}'] = df_fe.groupby('machine_id')[feature].transform(
                lambda x: x.rolling(window=window, min_periods=1).std().fillna(0)
            )

    # Rate of change features
    for feature in sensor_features:
        df_fe[f'{feature}_rate_of_change'] = df_fe.groupby('machine_id')[feature].diff().fillna(0)
        df_fe[f'{feature}_acceleration'] = df_fe.groupby('machine_id')[f'{feature}_rate_of_change'].diff().fillna(0)

    # Voltage features
    voltage_cols = ['voltage_l1_v', 'voltage_l2_v', 'voltage_l3_v']
    if all(c in df_fe.columns for c in voltage_cols):
        df_fe['voltage_mean'] = df_fe[voltage_cols].mean(axis=1)
        df_fe['voltage_std'] = df_fe[voltage_cols].std(axis=1)
        df_fe['voltage_imbalance'] = df_fe['voltage_std'] / (df_fe['voltage_mean'] + 0.1)

    # Clean up
    df_fe = df_fe.replace([np.inf, -np.inf], np.nan).fillna(0)

    return df_fe


def get_leakage_free_features(df_fe, asset_name):
    """Select features that don't cause data leakage."""
    exclude_cols = [
        'timestamp', 'machine_id', 'asset_type', 'shift_id', 'machine_personality',
        'feeder_id', 'nozzle_id', 'program_id', 'rack_id', 'component_size_mm', 'grid_sag_v',
        'time_since_start', 'sample_idx', 'hour_of_day', 'day_of_week',
        'failure_flag', 'failure_flag_noisy', 'failure_flag_observed',
        'failure_mode', 'failure_probability',
        'label_source', 'label_quality', 'time_to_failure',
        'throughput_parts_per_min', 'throughput_requests_per_min',
        'cumulative_revenue_lost', 'intervention_roi', 'cycle_time_ms',
        'health', 'machine_running', 'cumulative_running_time', 'pickup_success',
        'parts_count_lifetime', 'requests_count_lifetime',
        'time_since_last_failure', 'cumulative_failures', 'failure_rate_rolling',
    ]

    leakage_patterns = [
        'throughput', 'revenue', 'intervention', 'running_time',
        'failure', 'health', 'pickup_success', 'parts_count', 'requests_count',
        'spurious', 'integral', 'sample_idx', 'time_since'
    ]

    feature_cols = []
    for c in df_fe.columns:
        if c in exclude_cols:
            continue
        if any(pattern in c.lower() for pattern in leakage_patterns):
            continue
        if df_fe[c].dtype not in ['int64', 'float64', 'int32', 'float32']:
            continue
        feature_cols.append(c)

    return feature_cols
