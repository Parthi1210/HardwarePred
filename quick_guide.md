# 🚀 Quick Start Guide - Industrial Enhancements

A step-by-step guide to transform your predictive maintenance project into an industrial showcase.

---

## 📦 Setup (5 minutes)

### Install Required Packages

```bash
# Core packages
pip install fastapi uvicorn streamlit plotly shap mlflow

# ML packages (if not already installed)
pip install scikit-learn pandas numpy xgboost lightgbm

# Optional but recommended
pip install python-dotenv pytest
```

### Create Directory Structure

```bash
mkdir -p models api dashboard notebooks
```

---

## 🎯 Phase 1: Quick Wins (Day 1-2)

### 1. Save Your Trained Models (15 minutes)

Add this to the end of your `predictive_maintenance_ml.ipynb`:

```python
import pickle
import os

# Create models directory
os.makedirs('models', exist_ok=True)

# Save SMT model
with open('models/smt_model.pkl', 'wb') as f:
    pickle.dump(smt_best_model, f)

with open('models/smt_scaler.pkl', 'wb') as f:
    pickle.dump(scaler_smt, f)

with open('models/smt_features.pkl', 'wb') as f:
    pickle.dump(feature_cols_smt, f)

# Save Cooling model
with open('models/cooling_model.pkl', 'wb') as f:
    pickle.dump(cool_best_model, f)

with open('models/cooling_scaler.pkl', 'wb') as f:
    pickle.dump(scaler_cooling, f)

with open('models/cooling_features.pkl', 'wb') as f:
    pickle.dump(feature_cols_cooling, f)

print("✅ Models saved successfully!")
```

### 2. Add SHAP Explainability (30 minutes)

**Step 1:** Install SHAP
```bash
pip install shap
```

**Step 2:** Add to your notebook:

```python
import shap
import matplotlib.pyplot as plt

# For SMT model
print("Generating SHAP explanations for SMT model...")

# Create explainer (works best with tree-based models)
explainer_smt = shap.TreeExplainer(smt_best_model)

# Get SHAP values for a sample
X_test_sample = X_test_smt_scaled[:100]  # Use first 100 samples
shap_values_smt = explainer_smt.shap_values(X_test_sample)

# Summary plot
shap.summary_plot(shap_values_smt, X_test_sample, 
                  feature_names=feature_cols_smt, 
                  max_display=20, show=False)
plt.title('SMT Model - Feature Importance (SHAP)')
plt.tight_layout()
plt.savefig('shap_smt_summary.png', dpi=300, bbox_inches='tight')
plt.show()

# Feature importance DataFrame
shap_importance = pd.DataFrame({
    'feature': feature_cols_smt,
    'importance': np.abs(shap_values_smt).mean(axis=0)
}).sort_values('importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(shap_importance.head(10))
```

**Result:** You'll have explainable AI showing which sensors matter most!

### 3. Create Streamlit Dashboard (1 hour)

**Step 1:** Copy the dashboard file (already created: `dashboard/streamlit_app.py`)

**Step 2:** Run it:
```bash
streamlit run dashboard/streamlit_app.py
```

**Step 3:** Access at `http://localhost:8501`

**Customization:** Update the `get_machine_data()` function to load your actual data:

```python
@st.cache_data(ttl=60)
def get_machine_data():
    # Load your actual data
    df = pd.read_csv('enterprise_digital_twin_data.csv')
    
    # Calculate health scores (simplified example)
    # In production, use your actual model predictions
    df['health_score'] = np.random.uniform(40, 100, len(df))
    df['failure_probability'] = np.random.uniform(0, 0.6, len(df))
    df['status'] = df.apply(lambda x: 
        'Critical' if x['health_score'] < 50 else 
        'Warning' if x['health_score'] < 70 else 'Healthy', axis=1)
    
    return df
```

### 4. Deploy FastAPI REST API (45 minutes)

**Step 1:** Update `api/app.py` with your feature engineering function:

Find this function in `api/app.py`:
```python
def engineer_features_realtime(data: dict, asset_type: str) -> pd.DataFrame:
```

Replace it with your actual feature engineering logic from your notebook.

**Step 2:** Run the API:
```bash
cd api
python app.py
```

Or:
```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```

**Step 3:** Test it:
```bash
# Health check
curl http://localhost:8000/health

# Test prediction (update with your actual feature values)
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "timestamp": "2024-01-29T10:00:00",
    "machine_id": "NPM-DX_01",
    "asset_type": "SMT",
    "vacuum_pressure_kpa": -70.5,
    "z_axis_current_amp": 0.8,
    "motor_rpm": 3000
  }'
```

**Step 4:** View API docs at `http://localhost:8000/docs`

---

## 🎯 Phase 2: Advanced Features (Day 3-5)

### 5. Add MLflow Model Tracking (30 minutes)

**Step 1:** Add to your training notebook:

```python
import mlflow
import mlflow.sklearn

# Set experiment
mlflow.set_experiment("predictive_maintenance")

# Log SMT model
with mlflow.start_run(run_name="SMT_Best_Model"):
    mlflow.log_param("model_type", smt_best_model_name)
    mlflow.log_param("n_features", len(feature_cols_smt))
    mlflow.log_metric("recall", recall_score(y_test_smt, smt_y_pred_opt))
    mlflow.log_metric("f1_score", f1_score(y_test_smt, smt_y_pred_opt))
    mlflow.log_metric("precision", precision_score(y_test_smt, smt_y_pred_opt))
    mlflow.sklearn.log_model(smt_best_model, "smt_model")

# Log Cooling model
with mlflow.start_run(run_name="Cooling_Best_Model"):
    mlflow.log_param("model_type", cooling_best_model_name)
    mlflow.log_param("n_features", len(feature_cols_cooling))
    mlflow.log_metric("recall", recall_score(y_test_cooling, cool_y_pred_opt))
    mlflow.log_metric("f1_score", f1_score(y_test_cooling, cool_y_pred_opt))
    mlflow.log_metric("precision", precision_score(y_test_cooling, cool_y_pred_opt))
    mlflow.sklearn.log_model(cool_best_model, "cooling_model")

print("✅ Models logged to MLflow!")
```

**Step 2:** View MLflow UI:
```bash
mlflow ui
# Access at http://localhost:5000
```

### 6. Implement RUL Prediction (2-3 hours)

**Step 1:** Add RUL calculation to your notebook:

```python
def calculate_rul(df, failure_window_hours=500):
    """Calculate Remaining Useful Life"""
    df = df.copy()
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values(['machine_id', 'timestamp'])
    df['rul'] = np.nan
    
    for machine_id in df['machine_id'].unique():
        machine_data = df[df['machine_id'] == machine_id].copy()
        failures = machine_data[machine_data['failure_flag'] == 1]
        
        if len(failures) > 0:
            failure_time = failures['timestamp'].min()
            machine_data['time_to_failure'] = (
                failure_time - machine_data['timestamp']
            ).dt.total_seconds() / 3600
            machine_data['rul'] = np.clip(machine_data['time_to_failure'], 0, failure_window_hours)
            machine_data.loc[machine_data['timestamp'] > failure_time, 'rul'] = 0
            df.loc[df['machine_id'] == machine_id, 'rul'] = machine_data['rul'].values
        else:
            df.loc[df['machine_id'] == machine_id, 'rul'] = failure_window_hours
    
    return df

# Calculate RUL
df_rul = calculate_rul(df)
```

**Step 2:** Train RUL regression model:

```python
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Prepare data
df_smt_rul = df_rul[df_rul['asset_type'] == 'SMT'].dropna(subset=['rul'])
X_rul = df_smt_rul[feature_cols_smt].fillna(0)
y_rul = df_smt_rul['rul']

# Split
X_train_rul, X_test_rul, y_train_rul, y_test_rul = train_test_split(
    X_rul, y_rul, test_size=0.2, random_state=42
)

# Scale
X_train_rul_scaled = scaler_smt.transform(X_train_rul)
X_test_rul_scaled = scaler_smt.transform(X_test_rul)

# Train
rul_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rul_model.fit(X_train_rul_scaled, y_train_rul)

# Evaluate
y_pred_rul = rul_model.predict(X_test_rul_scaled)
mae = mean_absolute_error(y_test_rul, y_pred_rul)
r2 = r2_score(y_test_rul, y_pred_rul)

print(f"RUL Prediction - MAE: {mae:.2f} hours, R²: {r2:.4f}")
```

---

## 📊 Demo Preparation Checklist

### Before Showcasing:

- [ ] **Models Saved**
  ```bash
  ls models/
  # Should see: smt_model.pkl, smt_scaler.pkl, smt_features.pkl
  #              cooling_model.pkl, cooling_scaler.pkl, cooling_features.pkl
  ```

- [ ] **API Running**
  ```bash
  curl http://localhost:8000/health
  # Should return: {"status": "healthy", ...}
  ```

- [ ] **Dashboard Running**
  ```bash
  # Open http://localhost:8501 in browser
  # Should see dashboard with data
  ```

- [ ] **SHAP Plots Generated**
  ```bash
  ls *.png
  # Should see: shap_smt_summary.png
  ```

### Demo Script (15 minutes):

1. **Problem Statement** (2 min)
   - "Unplanned downtime costs $X per hour"
   - "Current reactive maintenance is inefficient"

2. **Solution Overview** (3 min)
   - Show dashboard overview page
   - Highlight critical machines
   - Show health scores

3. **Model Performance** (3 min)
   - Show model metrics (Recall, F1)
   - Demonstrate API endpoint
   - Show real-time prediction

4. **Explainability** (2 min)
   - Show SHAP plots
   - Explain top features
   - Build trust in predictions

5. **Business Value** (3 min)
   - Show cost-benefit analysis
   - Calculate ROI
   - Show maintenance recommendations

6. **Technical Details** (2 min)
   - Show MLflow experiment tracking
   - Explain architecture
   - Discuss scalability

---

## 🐳 Docker Deployment (Optional)

### Create Dockerfile:

```dockerfile
FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY requirements_api.txt .
RUN pip install --no-cache-dir -r requirements_api.txt

# Copy application
COPY api/ ./api/
COPY models/ ./models/

EXPOSE 8000

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Build and Run:

```bash
docker build -t predictive-maintenance-api .
docker run -p 8000:8000 predictive-maintenance-api
```

---

## ☁️ Quick Cloud Deploy

### Streamlit Cloud (Free):

1. Push code to GitHub
2. Go to https://streamlit.io/cloud
3. Connect repository
4. Deploy!

### Heroku (Free tier):

```bash
# Create Procfile
echo "web: uvicorn api.app:app --host 0.0.0.0 --port \$PORT" > Procfile

# Deploy
heroku create your-app-name
git push heroku main
```

---

## 🎯 Key Files Summary

| File | Purpose | Time to Implement |
|------|---------|-------------------|
| `models/*.pkl` | Saved models | 15 min |
| `api/app.py` | REST API | 45 min |
| `dashboard/streamlit_app.py` | Dashboard | 1 hour |
| SHAP code | Explainability | 30 min |
| MLflow code | Model tracking | 30 min |
| RUL prediction | Advanced feature | 2-3 hours |

**Total Time: ~5-6 hours for basic industrial showcase**

---

## 🆘 Troubleshooting

### Problem: API can't find models
**Solution:** Check file paths in `api/app.py`. Models should be in `models/` directory.

### Problem: Dashboard shows no data
**Solution:** Update `get_machine_data()` function to load your actual CSV file.

### Problem: SHAP takes too long
**Solution:** Reduce sample size: `X_test_sample = X_test_scaled[:50]`

### Problem: Import errors
**Solution:** Install missing packages: `pip install <package_name>`

---

## 📈 Success Metrics

Track these for your showcase:

- ✅ **Model Performance**: Recall >95%, F1 >90%
- ✅ **API Latency**: <100ms per prediction
- ✅ **Dashboard Load Time**: <2 seconds
- ✅ **Explainability**: SHAP plots generated
- ✅ **Model Versioning**: MLflow tracking active

---

## 🎓 Next Steps After Quick Start

1. **Week 1**: Complete Phase 1 (Quick Wins)
2. **Week 2**: Add Phase 2 features (RUL, MLflow)
3. **Week 3**: Deploy to cloud
4. **Week 4**: Gather feedback and iterate

---

## 💡 Pro Tips

1. **Start Simple**: Get basic API + Dashboard working first
2. **Test Incrementally**: Test each component before moving on
3. **Use Mock Data**: Start with sample data, then connect real data
4. **Document As You Go**: Add comments explaining your choices
5. **Show Business Value**: Always connect technical features to business impact

---

## 📞 Quick Reference Commands

```bash
# Start API
cd api && python app.py

# Start Dashboard
streamlit run dashboard/streamlit_app.py

# Start MLflow UI
mlflow ui

# Test API
curl http://localhost:8000/health

# View API docs
open http://localhost:8000/docs
```

---

**You're ready to build an industrial-grade predictive maintenance system! 🚀**

Start with Phase 1, and you'll have a working demo in just a few hours!
