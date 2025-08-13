from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import os
import pickle
import datetime
from datetime import timedelta
import random

# Try to import TensorFlow for LSTM model
try:
    import tensorflow as tf
    from tensorflow.keras.models import load_model
    KERAS_AVAILABLE = True
except ImportError:
    KERAS_AVAILABLE = False
    tf = None

app = Flask(__name__)

# Create a logger
import logging
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                   handlers=[logging.FileHandler("app.log"), logging.StreamHandler()])
logger = logging.getLogger(__name__)

def create_temporal_features(dates):
    """
    Create cyclical temporal features from datetime objects
    """
    df = pd.DataFrame({'Date': dates})
    df['Month'] = df['Date'].dt.month
    df['DayOfWeek'] = df['Date'].dt.dayofweek
    df['DayOfYear'] = df['Date'].dt.dayofyear
    df['Year'] = df['Date'].dt.year
    df['Day'] = df['Date'].dt.day
    df['IsWeekend'] = (df['DayOfWeek'] >= 5).astype(int)
    df['Quarter'] = df['Date'].dt.quarter

    # Create cyclical features
    df['Month_sin'] = np.sin(2 * np.pi * df['Month'] / 12)
    df['Month_cos'] = np.cos(2 * np.pi * df['Month'] / 12)
    df['DayOfWeek_sin'] = np.sin(2 * np.pi * df['DayOfWeek'] / 7)
    df['DayOfWeek_cos'] = np.cos(2 * np.pi * df['DayOfWeek'] / 7)
    df['DayOfYear_sin'] = np.sin(2 * np.pi * df['DayOfYear'] / 365)
    df['DayOfYear_cos'] = np.cos(2 * np.pi * df['DayOfYear'] / 365)

    return df

def create_engineered_features(df, base_features):
    """
    Create lagged and moving average features
    """
    # Create lagged features
    for feature in base_features:
        if feature != 'AQI':
            df[f'{feature}_lag1'] = df[feature].shift(1)
            df[f'{feature}_lag3'] = df[feature].shift(3)
    
    # Create rolling averages
    for feature in base_features:
        if feature != 'AQI':
            df[f'{feature}_ma7'] = df[feature].rolling(window=7, min_periods=1).mean()
            df[f'{feature}_ma30'] = df[feature].rolling(window=30, min_periods=1).mean()
    
    return df

# Load models and scalers
logger.info("Loading models and scalers...")
models = {}
feature_scaler = None
target_scaler = None
feature_columns = []
historical_data = None
last_date = None
monthly_patterns = None
dow_patterns = None
yearly_trend = 0.02

# Load scalers
try:
    with open('models/feature_scaler.pkl', 'rb') as f:
        feature_scaler = pickle.load(f)
    logger.info("Feature scaler loaded successfully")
except Exception as e:
    logger.error(f"Failed to load feature scaler: {e}")

try:
    with open('models/target_scaler.pkl', 'rb') as f:
        target_scaler = pickle.load(f)
    logger.info("Target scaler loaded successfully")
except Exception as e:
    logger.error(f"Failed to load target scaler: {e}")

# Load feature list
try:
    with open('models/feature_list.pkl', 'rb') as f:
        feature_columns = pickle.load(f)
    logger.info(f"Feature list loaded: {len(feature_columns)} features")
except Exception as e:
    logger.error(f"Failed to load feature list: {e}")

# Load traditional ML models
# Load traditional ML models
model_files = {
    'random_forest': 'models/random_forest_model.pkl',
    'gradient_boosting': 'models/gradient_boosting_model.pkl',
    'extra_trees': 'models/extra_trees_model.pkl',
    'xgboost': 'models/xgboost_model.pkl',
    'hist_gradient_boosting': 'models/hist_gradient_boosting_model.pkl',
    'linear_regression': 'models/linear_regression_model.pkl'  # optional
}

for name, path in model_files.items():
    try:
        with open(path, 'rb') as f:
            models[name] = pickle.load(f)
        logger.info(f"{name.replace('_', ' ').title()} model loaded successfully")
    except Exception as e:
        logger.warning(f"Failed to load {name.replace('_', ' ')} model: {e}")


try:
    with open('models/linear_regression_model.pkl', 'rb') as f:
        models['linear_regression'] = pickle.load(f)
    logger.info("Linear Regression model loaded successfully")
except Exception as e:
    logger.warning(f"Failed to load Linear Regression model: {e}")

# Load LSTM model if available
if KERAS_AVAILABLE:
    try:
        models['lstm'] = load_model('models/lstm_model.keras')
        logger.info("LSTM model loaded successfully")
    except Exception as e:
        logger.warning(f"Failed to load LSTM model: {e}")
else:
    logger.warning("TensorFlow not available - LSTM model cannot be loaded")

# Load historical data for seasonal patterns
try:
    historical_data = pd.read_csv('processed_aqi_data.csv')
    historical_data['Date'] = pd.to_datetime(historical_data['Date'])
    last_date = historical_data['Date'].max()
    logger.info(f"Loaded historical data ending at {last_date}")
    
    # Define base pollutant features
    base_pollutant_features = ['CO', 'PM10', 'PM2.5', 'NO2', 'O3', 'SO2', 'AQI']
    available_features = [f for f in base_pollutant_features if f in historical_data.columns]
    
    # Create temporal features
    temporal_df = create_temporal_features(historical_data['Date'])
    for col in temporal_df.columns:
        if col != 'Date':
            historical_data[col] = temporal_df[col]
    
    # Create engineered features
    historical_data = create_engineered_features(historical_data, available_features)
    
    # Extract seasonal patterns by month
    historical_data['Month'] = historical_data['Date'].dt.month
    monthly_patterns = historical_data.groupby('Month').agg({
        'AQI': 'mean',
        'PM2.5': 'mean',
        'PM10': 'mean',
        'NO2': 'mean',
        'SO2': 'mean',
        'CO': 'mean',
        'O3': 'mean'
    })
    
    # Extract day of week patterns
    historical_data['DayOfWeek'] = historical_data['Date'].dt.dayofweek
    dow_patterns = historical_data.groupby('DayOfWeek').agg({
        'AQI': 'mean',
        'PM2.5': 'mean',
        'PM10': 'mean',
        'NO2': 'mean',
        'SO2': 'mean',
        'CO': 'mean',
        'O3': 'mean'
    })
    
    # Calculate yearly trend if data spans multiple years
    if historical_data['Date'].dt.year.nunique() > 1:
        historical_data['Year'] = historical_data['Date'].dt.year
        yearly_avg_aqi = historical_data.groupby('Year').agg({'AQI': 'mean'})
        yearly_trend = yearly_avg_aqi['AQI'].pct_change().mean()
        if pd.isna(yearly_trend):
            yearly_trend = 0.02
    else:
        yearly_trend = 0.02
    
    logger.info("Seasonal patterns extracted successfully")
    
except Exception as e:
    logger.error(f"Error loading historical data: {e}")
    last_date = datetime.datetime.now() - timedelta(days=1)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Check if we have at least one model loaded
        if not models:
            return jsonify({'error': 'No models loaded. Please check server logs.'})
        
        # Get the input date from the form
        input_date = request.form.get('prediction_date')
        target_date = pd.to_datetime(input_date)
        
        # Ensure the date is in the future
        if last_date is not None:
            days_diff = (target_date - last_date).days
            if days_diff <= 0:
                return jsonify({'error': 'Please select a future date.'})
        else:
            today = datetime.datetime.now().date()
            days_diff = (target_date.date() - today).days
            if days_diff < 0:
                return jsonify({'error': 'Please select a future date.'})

        # Make prediction using the best available model
        predicted_aqi = predict_aqi_for_date(target_date, days_diff)
        
        # Ensure AQI is non-negative and reasonable
        predicted_aqi = max(0, predicted_aqi)
        predicted_aqi = min(500, predicted_aqi)  # Cap at 500 (extreme levels)
        
        category, color = get_aqi_category(predicted_aqi)

        # Generate realistic pollutant estimates based on AQI
        pollutants = estimate_pollutants_from_aqi(predicted_aqi, target_date)

        return jsonify({
            'date': input_date,
            'aqi': round(predicted_aqi, 2),
            'category': category,
            'color': color,
            'pollutants': pollutants,
            'model_used': get_best_available_model()
        })

    except Exception as e:
        logger.exception(f"Error in prediction: {e}")
        return jsonify({'error': f"Prediction error: {str(e)}"})

def predict_aqi_for_date(target_date, days_ahead):
    """
    Make AQI prediction for a specific date using the best available model
    """
    # Create features for the target date
    features_df = create_prediction_features(target_date, days_ahead)
    
    # Get the best available model
    model_name = get_best_available_model()
    model = models[model_name]
    
    if model_name == 'lstm':
        return predict_with_lstm(model, features_df, target_date, days_ahead)
    else:
        return predict_with_traditional_model(model, features_df, target_date, days_ahead)

def create_prediction_features(target_date, days_ahead):
    """
    Create feature vector for prediction date
    """
    # Create temporal features for the target date
    temporal_df = create_temporal_features([target_date])
    
    # Get seasonal patterns for the target date
    target_month = target_date.month
    target_dow = target_date.dayofweek
    
    # Estimate pollutant values based on historical patterns
    if monthly_patterns is not None and dow_patterns is not None:
        # Use seasonal patterns
        monthly_avg = monthly_patterns.loc[target_month]
        dow_avg = dow_patterns.loc[target_dow]
        
        # Combine monthly and day-of-week patterns
        base_pollutants = (monthly_avg + dow_avg) / 2
    else:
        # Use default values if patterns not available
        base_pollutants = pd.Series({
            'CO': 1.5, 'PM10': 45, 'PM2.5': 25, 'NO2': 35, 'O3': 50, 'SO2': 8, 'AQI': 75
        })
    
    # Add some variation based on days ahead
    variation = np.random.uniform(0.9, 1.1, size=len(base_pollutants))
    base_pollutants = base_pollutants * variation
    
    # Apply yearly trend if predicting far in the future
    if last_date is not None:
        years_ahead = (target_date.year - last_date.year) + (target_date.month - last_date.month) / 12
        trend_factor = (1 + yearly_trend) ** years_ahead
        base_pollutants = base_pollutants * trend_factor
    
    # Create a dataframe with all required features
    feature_data = {}
    
    # Add temporal features
    for col in temporal_df.columns:
        if col != 'Date':
            feature_data[col] = temporal_df[col].iloc[0]
    
    # Add base pollutant features (excluding AQI as it's the target)
    for pollutant in ['CO', 'PM10', 'PM2.5', 'NO2', 'O3', 'SO2']:
        if pollutant in base_pollutants:
            feature_data[pollutant] = base_pollutants[pollutant]
    
    # Create engineered features (lagged and moving averages)
    # For prediction, we'll use the base values with some variation
    for pollutant in ['CO', 'PM10', 'PM2.5', 'NO2', 'O3', 'SO2']:
        if pollutant in feature_data:
            base_val = feature_data[pollutant]
            # Simulate lagged values with slight variation
            feature_data[f'{pollutant}_lag1'] = base_val * np.random.uniform(0.95, 1.05)
            feature_data[f'{pollutant}_lag3'] = base_val * np.random.uniform(0.9, 1.1)
            # Simulate moving averages
            feature_data[f'{pollutant}_ma7'] = base_val * np.random.uniform(0.98, 1.02)
            feature_data[f'{pollutant}_ma30'] = base_val * np.random.uniform(0.96, 1.04)
    
    # Create DataFrame
    features_df = pd.DataFrame([feature_data])
    
    # Ensure all required features are present
    for col in feature_columns:
        if col not in features_df.columns:
            # Use a default value or interpolate
            features_df[col] = 0
    
    # Reorder columns to match training order
    features_df = features_df[feature_columns]
    
    return features_df

def predict_with_traditional_model(model, features_df, target_date, days_ahead):
    """
    Make prediction using traditional ML model
    """
    try:
        # Scale features if scaler is available
        if feature_scaler is not None:
            features_scaled = feature_scaler.transform(features_df)
            
            # Check if this is Linear Regression (needs scaled features)
            model_type = type(model).__name__
            if model_type == 'LinearRegression':
                prediction = model.predict(features_scaled)[0]
            else:
                # Random Forest uses original features
                prediction = model.predict(features_df)[0]
        else:
            prediction = model.predict(features_df)[0]
        
        # Add some uncertainty for future predictions
        uncertainty_factor = min(1.0 + days_ahead * 0.005, 1.2)
        variation = np.random.uniform(1.0 - uncertainty_factor * 0.1, 
                                     1.0 + uncertainty_factor * 0.1)
        
        return prediction * variation
        
    except Exception as e:
        logger.error(f"Error in traditional model prediction: {e}")
        # Fallback to seasonal average
        return get_seasonal_fallback(target_date)

def predict_with_lstm(model, features_df, target_date, days_ahead):
    """
    Make prediction using LSTM model (simplified version)
    Note: This is a simplified approach. For full LSTM prediction,
    you would need the sequence of previous days.
    """
    try:
        # For LSTM, we would normally need a sequence of past data
        # This is a simplified approach using current features
        if feature_scaler is not None:
            features_scaled = feature_scaler.transform(features_df)
            
            # Create a dummy sequence (this is not ideal but allows the app to work)
            # In a real implementation, you'd maintain a rolling window of past data
            sequence_length = 30
            dummy_sequence = np.tile(features_scaled, (sequence_length, 1))
            lstm_input = dummy_sequence.reshape(1, sequence_length, features_scaled.shape[1])
            
            prediction_scaled = model.predict(lstm_input)[0][0]
            
            # Transform back to original scale if target scaler is available
            if target_scaler is not None:
                prediction = target_scaler.inverse_transform([[prediction_scaled]])[0][0]
            else:
                prediction = prediction_scaled * 100  # Rough estimate
            
            # Add uncertainty
            uncertainty_factor = min(1.0 + days_ahead * 0.005, 1.2)
            variation = np.random.uniform(1.0 - uncertainty_factor * 0.1, 
                                         1.0 + uncertainty_factor * 0.1)
            
            return prediction * variation
        else:
            return get_seasonal_fallback(target_date)
            
    except Exception as e:
        logger.error(f"Error in LSTM prediction: {e}")
        return get_seasonal_fallback(target_date)

def get_seasonal_fallback(target_date):
    """
    Get a fallback prediction based on seasonal patterns
    """
    if monthly_patterns is not None:
        target_month = target_date.month
        return monthly_patterns.loc[target_month, 'AQI'] * np.random.uniform(0.9, 1.1)
    else:
        # Very basic fallback
        return 75 + np.random.uniform(-20, 20)

def get_best_available_model():
    """
    Return the name of the best available model
    """
    if 'extra_trees' in models:
        return 'extra_trees'
    elif 'lstm' in models:
        return 'lstm'
    elif 'random_forest' in models:
        return 'random_forest'
    elif 'linear_regression' in models:
        return 'linear_regression'
    else:
        return None

def estimate_pollutants_from_aqi(aqi, target_date):
    """
    Estimate individual pollutant values based on predicted AQI
    """
    # Use historical relationships if available
    if monthly_patterns is not None:
        target_month = target_date.month
        monthly_avg = monthly_patterns.loc[target_month]
        
        # Scale pollutants based on AQI ratio
        aqi_ratio = aqi / monthly_avg['AQI']
        
        pollutants = {
            'PM2.5': round(monthly_avg['PM2.5'] * aqi_ratio * np.random.uniform(0.9, 1.1), 2),
            'PM10': round(monthly_avg['PM10'] * aqi_ratio * np.random.uniform(0.9, 1.1), 2),
            'NO2': round(monthly_avg['NO2'] * aqi_ratio * np.random.uniform(0.9, 1.1), 2),
            'SO2': round(monthly_avg['SO2'] * aqi_ratio * np.random.uniform(0.9, 1.1), 2),
            'CO': round(monthly_avg['CO'] * aqi_ratio * np.random.uniform(0.9, 1.1), 2),
            'O3': round(monthly_avg['O3'] * aqi_ratio * np.random.uniform(0.9, 1.1), 2)
        }
    else:
        # Rough estimates based on typical AQI relationships
        base_factor = aqi / 100
        pollutants = {
            'PM2.5': round(25 * base_factor * np.random.uniform(0.8, 1.2), 2),
            'PM10': round(45 * base_factor * np.random.uniform(0.8, 1.2), 2),
            'NO2': round(35 * base_factor * np.random.uniform(0.8, 1.2), 2),
            'SO2': round(8 * base_factor * np.random.uniform(0.8, 1.2), 2),
            'CO': round(1.5 * base_factor * np.random.uniform(0.8, 1.2), 2),
            'O3': round(50 * base_factor * np.random.uniform(0.8, 1.2), 2)
        }
    
    # Ensure non-negative values
    for key in pollutants:
        pollutants[key] = max(0, pollutants[key])
    
    return pollutants

def get_aqi_category(aqi):
    """Determine AQI category and color based on value"""
    if aqi <= 50: return "Good", "#00e400"
    elif aqi <= 100: return "Moderate", "#ffff00"
    elif aqi <= 150: return "Unhealthy for Sensitive Groups", "#ff7e00"
    elif aqi <= 200: return "Unhealthy", "#ff0000"
    elif aqi <= 300: return "Very Unhealthy", "#8f3f97"
    else: return "Hazardous", "#7e0023"

if __name__ == '__main__':
    # Log which models are available
    logger.info("=" * 50)
    logger.info("AQI PREDICTION SERVICE STARTING")
    logger.info("=" * 50)
    logger.info(f"Available models: {list(models.keys())}")
    logger.info(f"Best model: {get_best_available_model()}")
    logger.info(f"Feature scaler loaded: {feature_scaler is not None}")
    logger.info(f"Target scaler loaded: {target_scaler is not None}")
    logger.info(f"Historical data loaded: {historical_data is not None}")
    logger.info(f"Feature columns: {len(feature_columns)}")
    logger.info("=" * 50)
    
    app.run(debug=True)