"""
FastAPI REST API for Predictive Maintenance Model Inference
Production-ready API for real-time failure predictions
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Predictive Maintenance API",
    description="Real-time hardware failure prediction API",
    version="1.0.0"
)

# CORS middleware for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for models and preprocessors
models = {}
scalers = {}
feature_columns = {}

# Load models on startup
@app.on_event("startup")
async def load_models():
    """Load trained models and preprocessors"""
    try:
        # Load SMT model
        with open("models/smt_model.pkl", "rb") as f:
            models['SMT'] = pickle.load(f)
        with open("models/smt_scaler.pkl", "rb") as f:
            scalers['SMT'] = pickle.load(f)
        with open("models/smt_features.pkl", "rb") as f:
            feature_columns['SMT'] = pickle.load(f)
        
        # Load Cooling model
        with open("models/cooling_model.pkl", "rb") as f:
            models['COOLING'] = pickle.load(f)
        with open("models/cooling_scaler.pkl", "rb") as f:
            scalers['COOLING'] = pickle.load(f)
        with open("models/cooling_features.pkl", "rb") as f:
            feature_columns['COOLING'] = pickle.load(f)
        
        logger.info("Models loaded successfully")
    except Exception as e:
        logger.error(f"Error loading models: {e}")
        raise


# Pydantic models for request/response
class SensorData(BaseModel):
    """Single sensor reading"""
    timestamp: str
    machine_id: str
    asset_type: str = Field(..., description="Either 'SMT' or 'COOLING'")
    
    # SMT-specific fields (optional)
    vacuum_pressure_kpa: Optional[float] = None
    z_axis_current_amp: Optional[float] = None
    motor_rpm: Optional[int] = None
    vibration_g_rms: Optional[float] = None
    
    # Cooling-specific fields (optional)
    gpu_temp_celsius: Optional[float] = None
    coolant_flow_lpm: Optional[float] = None
    pump_rpm: Optional[float] = None
    diff_pressure_psi: Optional[float] = None
    
    # Common fields
    voltage_l1_v: Optional[float] = None
    voltage_l2_v: Optional[float] = None
    voltage_l3_v: Optional[float] = None
    shift_id: Optional[int] = None
    machine_running: Optional[int] = None


class PredictionResponse(BaseModel):
    """Prediction response"""
    machine_id: str
    asset_type: str
    failure_probability: float = Field(..., ge=0, le=1)
    health_score: float = Field(..., ge=0, le=100)
    status: str  # "Healthy", "Warning", "Critical"
    recommended_action: str
    prediction_timestamp: str
    confidence: float


class BatchPredictionRequest(BaseModel):
    """Batch prediction request"""
    data: List[SensorData]


class BatchPredictionResponse(BaseModel):
    """Batch prediction response"""
    predictions: List[PredictionResponse]
    total_processed: int
    processing_time_ms: float


def engineer_features_realtime(data: dict, asset_type: str) -> pd.DataFrame:
    """
    Engineer features from raw sensor data for real-time prediction.
    This should match the feature engineering in training pipeline.
    """
    # Convert to DataFrame for easier manipulation
    df = pd.DataFrame([data])
    
    # Basic feature engineering (simplified - expand based on your pipeline)
    if asset_type == 'SMT':
        # Add moving averages, deltas, etc.
        # This is a placeholder - implement your actual feature engineering
        features = {}
        
        if 'vacuum_pressure_kpa' in data and data['vacuum_pressure_kpa'] is not None:
            features['vacuum_pressure_kpa'] = data['vacuum_pressure_kpa']
            # Add derived features
            # features['vacuum_delta'] = ...  # Calculate from history if available
        
        # Add more features based on your pipeline
        
    elif asset_type == 'COOLING':
        features = {}
        
        if 'gpu_temp_celsius' in data and data['gpu_temp_celsius'] is not None:
            features['gpu_temp_celsius'] = data['gpu_temp_celsius']
        
        if 'pump_rpm' in data and data['pump_rpm'] is not None:
            features['pump_rpm'] = data['pump_rpm']
        
        # Add more features
    
    # Convert to DataFrame with correct feature order
    feature_df = pd.DataFrame([features])
    
    # Ensure all required features are present
    required_features = feature_columns[asset_type]
    for feat in required_features:
        if feat not in feature_df.columns:
            feature_df[feat] = 0  # Default value or use imputation
    
    # Reorder columns to match training
    feature_df = feature_df[required_features]
    
    return feature_df


def calculate_health_score(failure_prob: float) -> dict:
    """Calculate health score and status from failure probability"""
    health_score = (1 - failure_prob) * 100
    
    if health_score < 50:
        status = "Critical"
        action = "Schedule immediate maintenance - failure predicted within 24 hours"
    elif health_score < 70:
        status = "Warning"
        action = "Schedule preventive maintenance - degradation detected"
    else:
        status = "Healthy"
        action = "Continue monitoring - no action required"
    
    return {
        'health_score': round(health_score, 2),
        'status': status,
        'recommended_action': action
    }


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Predictive Maintenance API",
        "version": "1.0.0",
        "endpoints": {
            "predict": "/predict",
            "predict_batch": "/predict/batch",
            "health": "/health",
            "model_info": "/model/info"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "models_loaded": list(models.keys()),
        "timestamp": datetime.now().isoformat()
    }


@app.get("/model/info")
async def model_info():
    """Get model information"""
    info = {}
    for asset_type in models.keys():
        model = models[asset_type]
        info[asset_type] = {
            "model_type": type(model).__name__,
            "features_count": len(feature_columns[asset_type]),
            "features": feature_columns[asset_type][:10]  # First 10 features
        }
    return info


@app.post("/predict", response_model=PredictionResponse)
async def predict(data: SensorData):
    """
    Single prediction endpoint
    
    Returns failure probability and health score for a single machine reading.
    """
    try:
        asset_type = data.asset_type.upper()
        
        if asset_type not in models:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown asset type: {asset_type}. Must be 'SMT' or 'COOLING'"
            )
        
        # Engineer features
        features_df = engineer_features_realtime(data.dict(), asset_type)
        
        # Scale features
        scaler = scalers[asset_type]
        features_scaled = scaler.transform(features_df)
        
        # Predict
        model = models[asset_type]
        failure_prob = model.predict_proba(features_scaled)[0][1]
        
        # Calculate health metrics
        health_info = calculate_health_score(failure_prob)
        
        # Calculate confidence (simplified - could use prediction variance)
        confidence = abs(failure_prob - 0.5) * 2  # Higher confidence when closer to 0 or 1
        
        return PredictionResponse(
            machine_id=data.machine_id,
            asset_type=asset_type,
            failure_probability=round(failure_prob, 4),
            health_score=health_info['health_score'],
            status=health_info['status'],
            recommended_action=health_info['recommended_action'],
            prediction_timestamp=datetime.now().isoformat(),
            confidence=round(confidence, 4)
        )
    
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(request: BatchPredictionRequest):
    """
    Batch prediction endpoint
    
    Process multiple predictions efficiently.
    """
    import time
    start_time = time.time()
    
    predictions = []
    
    try:
        for data in request.data:
            try:
                # Reuse single prediction logic
                asset_type = data.asset_type.upper()
                
                if asset_type not in models:
                    continue
                
                features_df = engineer_features_realtime(data.dict(), asset_type)
                scaler = scalers[asset_type]
                features_scaled = scaler.transform(features_df)
                
                model = models[asset_type]
                failure_prob = model.predict_proba(features_scaled)[0][1]
                
                health_info = calculate_health_score(failure_prob)
                confidence = abs(failure_prob - 0.5) * 2
                
                predictions.append(
                    PredictionResponse(
                        machine_id=data.machine_id,
                        asset_type=asset_type,
                        failure_probability=round(failure_prob, 4),
                        health_score=health_info['health_score'],
                        status=health_info['status'],
                        recommended_action=health_info['recommended_action'],
                        prediction_timestamp=datetime.now().isoformat(),
                        confidence=round(confidence, 4)
                    )
                )
            except Exception as e:
                logger.error(f"Error processing {data.machine_id}: {e}")
                continue
        
        processing_time = (time.time() - start_time) * 1000  # Convert to ms
        
        return BatchPredictionResponse(
            predictions=predictions,
            total_processed=len(predictions),
            processing_time_ms=round(processing_time, 2)
        )
    
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
