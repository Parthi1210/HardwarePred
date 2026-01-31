"""
SHAP Explainability Analysis for Predictive Maintenance Models
Add this to your notebook to generate model explanations
"""

import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import pickle
from sklearn.model_selection import train_test_split

def load_model_and_data(model_path, scaler_path, data_path, asset_type='SMT'):
    """Load trained model, scaler, and data"""
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)
    
    # Load your data
    df = pd.read_csv(data_path)
    df_asset = df[df['asset_type'] == asset_type].copy()
    
    return model, scaler, df_asset


def generate_shap_explanations(model, X_train, X_test, feature_names, sample_size=100):
    """
    Generate SHAP explanations for model predictions
    
    Parameters:
    -----------
    model : trained model
    X_train : training features (for background)
    X_test : test features (for explanation)
    feature_names : list of feature names
    sample_size : number of samples to explain (for performance)
    """
    
    # Sample for faster computation
    if len(X_test) > sample_size:
        X_test_sample = X_test[:sample_size]
    else:
        X_test_sample = X_test
    
    # Create SHAP explainer
    # For tree-based models (Random Forest, XGBoost, LightGBM)
    if hasattr(model, 'tree_'):
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test_sample)
    # For linear models
    elif hasattr(model, 'coef_'):
        explainer = shap.LinearExplainer(model, X_train[:1000])  # Use subset for background
        shap_values = explainer.shap_values(X_test_sample)
    # For other models (neural networks, etc.)
    else:
        explainer = shap.KernelExplainer(model.predict_proba, X_train[:100])
        shap_values = explainer.shap_values(X_test_sample)
    
    return explainer, shap_values, X_test_sample


def plot_shap_summary(shap_values, X_test_sample, feature_names, max_display=20):
    """Plot SHAP summary plot showing feature importance"""
    plt.figure(figsize=(12, 8))
    
    # Handle binary classification (use class 1 - failure)
    if isinstance(shap_values, list):
        shap_values_plot = shap_values[1]  # Use positive class
    else:
        shap_values_plot = shap_values
    
    shap.summary_plot(
        shap_values_plot, 
        X_test_sample, 
        feature_names=feature_names,
        max_display=max_display,
        show=False
    )
    plt.tight_layout()
    plt.savefig('shap_summary_plot.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_shap_waterfall(explainer, X_test_sample, feature_names, instance_idx=0):
    """Plot waterfall plot for a single prediction"""
    shap_values = explainer.shap_values(X_test_sample[instance_idx:instance_idx+1])
    
    if isinstance(shap_values, list):
        shap_values_plot = shap_values[1]
    else:
        shap_values_plot = shap_values
    
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_values_plot[0],
            base_values=explainer.expected_value[1] if isinstance(explainer.expected_value, list) else explainer.expected_value,
            data=X_test_sample.iloc[instance_idx] if isinstance(X_test_sample, pd.DataFrame) else X_test_sample[instance_idx],
            feature_names=feature_names
        ),
        show=False
    )
    plt.tight_layout()
    plt.savefig(f'shap_waterfall_instance_{instance_idx}.png', dpi=300, bbox_inches='tight')
    plt.show()


def plot_shap_dependence(shap_values, X_test_sample, feature_names, feature_name, interaction_feature=None):
    """Plot dependence plot for a specific feature"""
    if isinstance(shap_values, list):
        shap_values_plot = shap_values[1]
    else:
        shap_values_plot = shap_values
    
    shap.dependence_plot(
        feature_name,
        shap_values_plot,
        X_test_sample,
        feature_names=feature_names,
        interaction_index=interaction_feature,
        show=False
    )
    plt.tight_layout()
    plt.savefig(f'shap_dependence_{feature_name}.png', dpi=300, bbox_inches='tight')
    plt.show()


def get_feature_importance_df(shap_values, feature_names):
    """Convert SHAP values to feature importance DataFrame"""
    if isinstance(shap_values, list):
        shap_values_plot = shap_values[1]
    else:
        shap_values_plot = shap_values
    
    # Calculate mean absolute SHAP values
    importance = np.abs(shap_values_plot).mean(axis=0)
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    return importance_df


def explain_prediction_for_machine(model, scaler, machine_data, feature_names):
    """
    Explain prediction for a specific machine
    
    Parameters:
    -----------
    model : trained model
    scaler : fitted scaler
    machine_data : DataFrame with single row of machine data
    feature_names : list of feature names
    """
    # Prepare features
    X = machine_data[feature_names]
    X_scaled = scaler.transform(X)
    
    # Get prediction
    prediction = model.predict_proba(X_scaled)[0][1]
    
    # Get SHAP values
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_scaled)
    
    if isinstance(shap_values, list):
        shap_values_plot = shap_values[1][0]
    else:
        shap_values_plot = shap_values[0]
    
    # Create explanation DataFrame
    explanation_df = pd.DataFrame({
        'feature': feature_names,
        'value': X.iloc[0].values,
        'shap_value': shap_values_plot,
        'contribution': shap_values_plot
    }).sort_values('contribution', key=abs, ascending=False)
    
    print(f"Failure Probability: {prediction:.4f}")
    print(f"\nTop Contributing Features:")
    print(explanation_df.head(10).to_string(index=False))
    
    return explanation_df


# Example usage - run this block in notebook or: python notebooks/shap_explainability.py
if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from feature_engineering import engineer_features, get_leakage_free_features

    # Load model and data
    model, scaler, df = load_model_and_data(
        model_path='models/smt_model.pkl',
        scaler_path='models/smt_scaler.pkl',
        data_path='enterprise_digital_twin_data.csv',
        asset_type='SMT'
    )

    # Prepare features
    df_fe = engineer_features(df, 'SMT')
    feature_cols = get_leakage_free_features(df_fe, 'SMT')

    X = df_fe[feature_cols]
    y = df_fe['failure_flag']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Generate SHAP explanations
    explainer, shap_values, X_test_sample = generate_shap_explanations(
        model, X_train_scaled, X_test_scaled, feature_cols, sample_size=100
    )

    # Plot summary
    plot_shap_summary(shap_values, pd.DataFrame(X_test_sample, columns=feature_cols), feature_cols)

    # Plot waterfall for a specific instance
    plot_shap_waterfall(explainer, pd.DataFrame(X_test_sample, columns=feature_cols), feature_cols, instance_idx=0)

    # Get feature importance
    importance_df = get_feature_importance_df(shap_values, feature_cols)
    print(importance_df.head(20))

    # Explain specific machine
    machine_data = df_fe[df_fe['machine_id'] == 'NPM-DX_01'].iloc[-1:]
    explanation = explain_prediction_for_machine(model, scaler, machine_data, feature_cols)
