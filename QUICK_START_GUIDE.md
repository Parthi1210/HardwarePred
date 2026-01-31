# 🚀 Quick Start Guide - Industrial Enhancements

This guide helps you quickly implement the highest-impact enhancements to showcase your project at an industrial level.

## 📋 Prerequisites

```bash
# Install required packages
pip install -r requirements_api.txt

# For SHAP (if not already installed)
pip install shap

# For Streamlit dashboard
pip install streamlit plotly
```

## 🎯 Phase 1: Quick Wins (Week 1-2)

### 1. Add SHAP Explainability (2-3 hours)

**Steps:**
1. Open your notebook `predictive_maintenance_ml.ipynb`
2. Add a new cell at the end:
```python
# Import SHAP utilities
from notebooks.shap_explainability import *

# Load your trained model and data
model = smt_best_model  # Your best model
scaler = scaler_smt     # Your scaler
X_test_scaled = scaler.transform(X_test_smt)

# Generate explanations
explainer, shap_values, X_test_sample = generate_shap_explanations(
    model, X_train_smt_scaled, X_test_scaled, 
    feature_cols_smt, sample_size=100
)

# Plot summary
plot_shap_summary(shap_values, pd.DataFrame(X_test_sample, columns=feature_cols_smt), 
                  feature_cols_smt, max_display=20)
```

**Result**: You'll have explainable AI showing which features drive predictions.

### 2. Create Streamlit Dashboard (3-5 hours)

**Steps:**
1. Save your trained models:
```python
import pickle

# Save models after training
with open('models/smt_model.pkl', 'wb') as f:
    pickle.dump(smt_best_model, f)

with open('models/smt_scaler.pkl', 'wb') as f:
    pickle.dump(scaler_smt, f)

with open('models/smt_features.pkl', 'wb') as f:
    pickle.dump(feature_cols_smt, f)

# Repeat for cooling model
```

2. Run the dashboard:
```bash
streamlit run dashboard/streamlit_app.py
```

3. Access at `http://localhost:8501`

**Result**: Professional interactive dashboard for stakeholders.

### 3. Deploy FastAPI REST API (2-3 hours)

**Steps:**
1. Ensure models are saved (see step 2 above)

2. Update `api/app.py` with your actual feature engineering function:
   - Replace `engineer_features_realtime()` with your actual function
   - Update feature column names

3. Run the API:
```bash
cd api
python app.py
# Or: uvicorn app:app --host 0.0.0.0 --port 8000
```

4. Test the API:
```bash
# Health check
curl http://localhost:8000/health

# Single prediction
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "timestamp": "2024-01-29T10:00:00",
    "machine_id": "NPM-DX_01",
    "asset_type": "SMT",
    "vacuum_pressure_kpa": -70.5,
    "z_axis_current_amp": 0.8,
    "motor_rpm": 3000,
    "vibration_g_rms": 0.05
  }'
```

**Result**: Production-ready API for real-time predictions.

### 4. Add MLflow Tracking (1-2 hours)

**Steps:**
1. Add to your training notebook:
```python
import mlflow
import mlflow.sklearn

mlflow.set_experiment("predictive_maintenance")

with mlflow.start_run(run_name=f"SMT_{smt_best_model_name}"):
    # Log parameters
    mlflow.log_param("model_type", smt_best_model_name)
    mlflow.log_param("n_features", len(feature_cols_smt))
    
    # Log metrics
    mlflow.log_metric("recall", recall_score(y_test_smt, smt_y_pred_opt))
    mlflow.log_metric("f1_score", f1_score(y_test_smt, smt_y_pred_opt))
    mlflow.log_metric("precision", precision_score(y_test_smt, smt_y_pred_opt))
    
    # Log model
    mlflow.sklearn.log_model(smt_best_model, "model")
    
    # Log artifacts (plots, etc.)
    mlflow.log_artifact("confusion_matrix.png")
```

2. View results:
```bash
mlflow ui
# Access at http://localhost:5000
```

**Result**: Model versioning and experiment tracking.

---

## 🎯 Phase 2: High-Value Additions (Week 3-4)

### 5. Implement RUL Prediction (1 week)

**Steps:**
1. Add RUL calculation to your notebook:
```python
from notebooks.rul_prediction import calculate_rul, prepare_rul_data, train_rul_models

# Calculate RUL
df_rul = calculate_rul(df, failure_window_hours=500)

# Prepare data
X_rul, y_rul, feature_cols_rul = prepare_rul_data(df_rul, asset_type='SMT')

# Train RUL models
X_train_rul, X_test_rul, y_train_rul, y_test_rul = train_test_split(
    X_rul, y_rul, test_size=0.2, random_state=42
)

results_rul = train_rul_models(X_train_rul, X_test_rul, y_train_rul, y_test_rul)
```

**Result**: Predict "how long until failure" instead of just "will it fail".

### 6. Real-Time Monitoring Setup (1 week)

**Steps:**
1. Set up Kafka/Redis for streaming (or use simple file-based approach for demo)

2. Create monitoring script:
```python
# monitoring/realtime_monitor.py
import time
from api.app import predict
import pandas as pd

def monitor_machines(machine_ids, interval=60):
    """Monitor machines and generate alerts"""
    while True:
        for machine_id in machine_ids:
            # Fetch latest sensor data (replace with actual data source)
            sensor_data = fetch_latest_data(machine_id)
            
            # Predict
            prediction = predict(sensor_data)
            
            # Generate alert if needed
            if prediction.failure_probability > 0.5:
                send_alert(machine_id, prediction)
        
        time.sleep(interval)
```

**Result**: Real-time failure prediction system.

---

## 📊 Demo Preparation Checklist

### Before Showcasing:

- [ ] **Models Trained & Saved**
  - [ ] SMT model saved as `models/smt_model.pkl`
  - [ ] Cooling model saved as `models/cooling_model.pkl`
  - [ ] Scalers and feature lists saved

- [ ] **API Running**
  - [ ] FastAPI server running
  - [ ] Test predictions working
  - [ ] API documentation accessible

- [ ] **Dashboard Functional**
  - [ ] Streamlit dashboard running
  - [ ] All pages working
  - [ ] Visualizations displaying correctly

- [ ] **Documentation Complete**
  - [ ] README.md updated
  - [ ] API documentation (Swagger)
  - [ ] Model cards created

- [ ] **Demo Data Ready**
  - [ ] Sample predictions prepared
  - [ ] Success stories documented
  - [ ] ROI calculations ready

### Demo Script:

1. **Start with Problem** (2 min)
   - Show cost of unplanned downtime
   - Explain current reactive maintenance

2. **Show Solution** (5 min)
   - Demonstrate dashboard
   - Show real-time predictions
   - Explain model performance

3. **Explainability** (3 min)
   - Show SHAP plots
   - Explain which sensors matter most
   - Demonstrate trustworthiness

4. **Business Value** (3 min)
   - Show cost-benefit analysis
   - Calculate ROI
   - Show maintenance scheduling optimization

5. **Technical Deep Dive** (5 min)
   - Show API endpoints
   - Demonstrate model versioning (MLflow)
   - Explain architecture

6. **Q&A** (remaining time)

---

## 🐳 Docker Deployment (Optional)

Create `Dockerfile`:
```dockerfile
FROM python:3.10-slim

WORKDIR /app

COPY requirements_api.txt .
RUN pip install --no-cache-dir -r requirements_api.txt

COPY . .

EXPOSE 8000

CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8000"]
```

Build and run:
```bash
docker build -t predictive-maintenance-api .
docker run -p 8000:8000 predictive-maintenance-api
```

---

## ☁️ Cloud Deployment Options

### Option 1: AWS
- **API**: Deploy to AWS Lambda or ECS
- **Dashboard**: Deploy Streamlit to EC2 or use Streamlit Cloud
- **Models**: Store in S3, load on startup
- **Monitoring**: CloudWatch for logs and metrics

### Option 2: Azure
- **API**: Azure Functions or Container Instances
- **Dashboard**: Azure App Service
- **Models**: Azure Blob Storage
- **MLflow**: Azure ML for experiment tracking

### Option 3: Google Cloud
- **API**: Cloud Run (serverless containers)
- **Dashboard**: Cloud Run or App Engine
- **Models**: Cloud Storage
- **MLflow**: Vertex AI

---

## 📈 Success Metrics to Highlight

1. **Model Performance**
   - Recall: >95% (catches failures)
   - F1 Score: >90% (balanced performance)
   - False Positive Rate: <5% (minimizes unnecessary maintenance)

2. **Business Impact**
   - Downtime reduction: X%
   - Cost savings: $X per year
   - ROI: X%

3. **Technical Excellence**
   - API latency: <100ms
   - System uptime: >99.9%
   - Model inference time: <50ms

---

## 🎓 Learning Resources

- **FastAPI**: https://fastapi.tiangolo.com/
- **Streamlit**: https://docs.streamlit.io/
- **SHAP**: https://shap.readthedocs.io/
- **MLflow**: https://mlflow.org/docs/latest/index.html
- **MLOps**: "Designing Machine Learning Systems" by Chip Huyen

---

## 💡 Pro Tips

1. **Start Small**: Implement one enhancement at a time
2. **Test Thoroughly**: Ensure each component works before moving on
3. **Document Everything**: Future you will thank present you
4. **Get Feedback**: Show to colleagues early and often
5. **Focus on Value**: Emphasize business impact, not just technical features

---

## 🆘 Troubleshooting

### API won't start
- Check if port 8000 is available
- Verify models are in correct path
- Check Python version (3.8+)

### Dashboard shows errors
- Verify data format matches expected schema
- Check if API is running and accessible
- Review Streamlit logs

### SHAP plots not generating
- Ensure model is tree-based or use KernelExplainer
- Reduce sample size if taking too long
- Check feature names match

---

**Good luck with your industrial showcase! 🚀**
