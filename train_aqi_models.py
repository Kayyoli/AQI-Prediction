import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split, TimeSeriesSplit, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from datetime import datetime, timedelta

# Try to import additional libraries for better models
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    from sklearn.experimental import enable_hist_gradient_boosting
    from sklearn.ensemble import HistGradientBoostingRegressor
    HIST_GB_AVAILABLE = True
except ImportError:
    HIST_GB_AVAILABLE = False

try:
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout, GRU, Conv1D, MaxPooling1D, Flatten
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.optimizers import Adam
    from tensorflow.keras.regularizers import l2
    import tensorflow as tf
    print("1"*60)
    KERAS_AVAILABLE = True
    # Set seeds for reproducibility
    tf.random.set_seed(42)
except ImportError:
    print("2"*60)
    KERAS_AVAILABLE = False

warnings.filterwarnings('ignore')

# Set seeds for reproducibility
np.random.seed(42)

class ImprovedAQIModelTrainer:
    def __init__(self, data_path='processed_aqi_data.csv'):
        self.data_path = data_path
        self.models = {}
        self.scalers = {}
        self.feature_importance = {}
        self.model_scores = {}
        
        # Create directories
        os.makedirs('models', exist_ok=True)
        os.makedirs('plots', exist_ok=True)
        
        # Set random states for reproducibility
        self.random_state = 42
        
    def load_and_prepare_data(self):
        """Load and prepare the processed data with better feature engineering"""
        print("=" * 60)
        print("LOADING AND PREPARING DATA WITH ADVANCED FEATURES")
        print("=" * 60)
        
        try:
            self.data = pd.read_csv(self.data_path)
            print(f"✓ Data loaded successfully with {len(self.data)} rows and {self.data.shape[1]} columns")
        except FileNotFoundError:
            print(f"✗ Error: Could not find {self.data_path}")
            return False
        
        # Convert Date to datetime and sort by date
        if 'Date' in self.data.columns:
            self.data['Date'] = pd.to_datetime(self.data['Date'])
            self.data = self.data.sort_values('Date').reset_index(drop=True)
            print(f"✓ Date range: {self.data['Date'].min()} to {self.data['Date'].max()}")
        
        # Identify features
        self._identify_features()
        
        # Advanced feature engineering
        self._create_advanced_features()
        
        # Handle outliers
        self._handle_outliers()
        
        return True
    
    def _identify_features(self):
        """Identify available features in the dataset"""
        pollutant_candidates = ['AQI', 'CO', 'PM10', 'PM2.5', 'NO2', 'O3', 'SO2']
        self.pollutant_features = [col for col in pollutant_candidates if col in self.data.columns]
        
        temporal_candidates = ['Year', 'Month', 'Day', 'DayOfWeek', 'IsWeekend', 'Quarter']
        self.temporal_features = [col for col in temporal_candidates if col in self.data.columns]
        
        print(f"✓ Available pollutant features: {self.pollutant_features}")
        print(f"✓ Available temporal features: {self.temporal_features}")
    
    def _create_advanced_features(self):
        """Create advanced features for better predictions"""
        print("\n--- Creating Advanced Features ---")
        
        # 1. Cyclical encoding for temporal features
        if 'Month' in self.data.columns:
            self.data['Month_sin'] = np.sin(2 * np.pi * self.data['Month'] / 12)
            self.data['Month_cos'] = np.cos(2 * np.pi * self.data['Month'] / 12)
        
        if 'DayOfWeek' in self.data.columns:
            self.data['DayOfWeek_sin'] = np.sin(2 * np.pi * self.data['DayOfWeek'] / 7)
            self.data['DayOfWeek_cos'] = np.cos(2 * np.pi * self.data['DayOfWeek'] / 7)
        
        if 'Day' in self.data.columns:
            self.data['Day_sin'] = np.sin(2 * np.pi * self.data['Day'] / 31)
            self.data['Day_cos'] = np.cos(2 * np.pi * self.data['Day'] / 31)
        
        # 2. Multiple lag features for temporal dependencies
        lag_windows = [1, 2, 3, 7, 14, 30]  # 1 day, 2 days, 3 days, 1 week, 2 weeks, 1 month
        for feature in self.pollutant_features:
            if feature != 'AQI':
                for lag in lag_windows:
                    if len(self.data) > lag:
                        self.data[f'{feature}_lag{lag}'] = self.data[feature].shift(lag)
        
        # 3. Rolling statistics with different windows
        rolling_windows = [3, 7, 14, 30]
        for feature in self.pollutant_features:
            if feature != 'AQI':
                for window in rolling_windows:
                    if len(self.data) > window:
                        # Rolling mean
                        self.data[f'{feature}_ma{window}'] = self.data[feature].rolling(
                            window=window, min_periods=1).mean()
                        # Rolling std
                        self.data[f'{feature}_std{window}'] = self.data[feature].rolling(
                            window=window, min_periods=1).std()
                        # Rolling min/max
                        self.data[f'{feature}_min{window}'] = self.data[feature].rolling(
                            window=window, min_periods=1).min()
                        self.data[f'{feature}_max{window}'] = self.data[feature].rolling(
                            window=window, min_periods=1).max()
        
        # 4. Interaction features between pollutants
        pollutant_predictors = [f for f in self.pollutant_features if f != 'AQI']
        for i, pol1 in enumerate(pollutant_predictors):
            for pol2 in pollutant_predictors[i+1:]:
                if pol1 in self.data.columns and pol2 in self.data.columns:
                    # Ratio features
                    self.data[f'{pol1}_{pol2}_ratio'] = (self.data[pol1] + 1e-6) / (self.data[pol2] + 1e-6)
                    # Product features
                    self.data[f'{pol1}_{pol2}_product'] = self.data[pol1] * self.data[pol2]
        
        # 5. Rate of change features
        for feature in self.pollutant_features:
            if feature != 'AQI':
                self.data[f'{feature}_diff1'] = self.data[feature].diff(1)
                self.data[f'{feature}_diff7'] = self.data[feature].diff(7)
                # Percentage change
                self.data[f'{feature}_pct_change'] = self.data[feature].pct_change()
        
        # 6. Seasonal and trend decomposition features
        if 'Date' in self.data.columns:
            # Days since start
            self.data['days_since_start'] = (self.data['Date'] - self.data['Date'].min()).dt.days
            
            # Seasonal indicators
            self.data['is_summer'] = self.data['Month'].isin([6, 7, 8]).astype(int)
            self.data['is_winter'] = self.data['Month'].isin([12, 1, 2]).astype(int)
            self.data['is_monsoon'] = self.data['Month'].isin([7, 8, 9]).astype(int)
        
        # Fill NaN values with forward fill and then backward fill
        self.data = self.data.fillna(method='ffill').fillna(method='bfill')
        
        print(f"✓ Advanced features created. Data shape: {self.data.shape}")
    
    def _handle_outliers(self):
        """Handle outliers using IQR method for better model stability"""
        print("\n--- Handling Outliers ---")
        
        numeric_columns = self.data.select_dtypes(include=[np.number]).columns
        outlier_counts = {}
        
        for col in numeric_columns:
            if col not in ['Year', 'Month', 'Day', 'DayOfWeek', 'Quarter']:
                Q1 = self.data[col].quantile(0.25)
                Q3 = self.data[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 2.5 * IQR  # More conservative than 1.5
                upper_bound = Q3 + 2.5 * IQR
                
                outliers = ((self.data[col] < lower_bound) | (self.data[col] > upper_bound))
                outlier_count = outliers.sum()
                
                if outlier_count > 0:
                    outlier_counts[col] = outlier_count
                    # Cap outliers instead of removing them to preserve temporal structure
                    self.data[col] = np.clip(self.data[col], lower_bound, upper_bound)
        
        total_outliers = sum(outlier_counts.values())
        print(f"✓ Handled {total_outliers} outliers across {len(outlier_counts)} columns")
    
    def prepare_features_and_target(self):
        """Prepare features and target with better feature selection"""
        print("\n--- Preparing Features with Selection ---")
        
        self.target = 'AQI'
        
        # Get all potential features
        all_columns = list(self.data.columns)
        exclude_columns = ['Date', 'AQI']  # Exclude target and non-predictive columns
        
        potential_features = [col for col in all_columns if col not in exclude_columns]
        
        # Feature selection based on correlation with target
        correlations = {}
        for feature in potential_features:
            if self.data[feature].dtype in ['float64', 'int64']:
                corr = abs(self.data[feature].corr(self.data[self.target]))
                correlations[feature] = corr
        
        # Select top features based on correlation (remove features with very low correlation)
        min_correlation = 0.01
        selected_features = [f for f, corr in correlations.items() if corr >= min_correlation]
        
        # Remove highly correlated features to reduce multicollinearity
        feature_df = self.data[selected_features]
        corr_matrix = feature_df.corr().abs()
        upper_triangle = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        
        # Find features with correlation higher than 0.95
        high_corr_features = [column for column in upper_triangle.columns 
                             if any(upper_triangle[column] > 0.95)]
        
        # Remove highly correlated features
        final_features = [f for f in selected_features if f not in high_corr_features]
        
        self.feature_columns = final_features
        
        print(f"✓ Initial potential features: {len(potential_features)}")
        print(f"✓ Features after correlation filter: {len(selected_features)}")
        print(f"✓ Final features after multicollinearity removal: {len(self.feature_columns)}")
        
        # Prepare X and y
        self.X = self.data[self.feature_columns]
        self.y = self.data[self.target]
        
        print(f"✓ Feature matrix shape: {self.X.shape}")
        print(f"✓ Target vector shape: {self.y.shape}")
    
    def split_and_scale_data(self):
        """Split data using time-aware splitting and robust scaling"""
        print("\n--- Time-Aware Data Splitting and Scaling ---")
        
        # Time-aware split (no shuffling for time series)
        split_index = int(len(self.X) * 0.8)
        
        self.X_train = self.X.iloc[:split_index]
        self.X_test = self.X.iloc[split_index:]
        self.y_train = self.y.iloc[:split_index]
        self.y_test = self.y.iloc[split_index:]
        
        print(f"✓ Training set: {self.X_train.shape[0]} samples")
        print(f"✓ Test set: {self.X_test.shape[0]} samples")
        print(f"✓ Train period: {split_index} samples")
        print(f"✓ Test period: {len(self.X) - split_index} samples")
        
        # Use RobustScaler for better handling of outliers
        self.feature_scaler = RobustScaler()
        self.X_train_scaled = self.feature_scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.feature_scaler.transform(self.X_test)
        
        # Scale target for neural networks
        self.target_scaler = RobustScaler()
        self.y_train_scaled = self.target_scaler.fit_transform(self.y_train.values.reshape(-1, 1)).flatten()
        self.y_test_scaled = self.target_scaler.transform(self.y_test.values.reshape(-1, 1)).flatten()
        
        # Save scalers
        with open('models/feature_scaler.pkl', 'wb') as f:
            pickle.dump(self.feature_scaler, f)
        
        with open('models/target_scaler.pkl', 'wb') as f:
            pickle.dump(self.target_scaler, f)
        
        print("✓ Data scaled with RobustScaler and scalers saved")
    
    def train_ensemble_models(self):
        """Train multiple ensemble models with hyperparameter tuning"""
        print("\n" + "=" * 60)
        print("TRAINING ENSEMBLE MODELS WITH HYPERPARAMETER TUNING")
        print("=" * 60)
        
        models_to_train = {}
        
        # 1. Random Forest with hyperparameter tuning
        print("\n--- Training Optimized Random Forest ---")
        rf_param_grid = {
    'n_estimators': [100, 200],        # Reduced from 3 to 2 options
    'max_depth': [15, None],           # Reduced from 4 to 2 options  
    'min_samples_split': [2, 5],       # Reduced from 3 to 2 options
    'min_samples_leaf': [1, 2],        # Reduced from 3 to 2 options
    'max_features': ['sqrt', 'log2'],   # Reduced from 3 to 2 options
    'random_state': [42]               # Keep for reproducibility
}
        
        # Use TimeSeriesSplit for cross-validation
        tscv = TimeSeriesSplit(n_splits=5)
        
        rf_grid = GridSearchCV(
            RandomForestRegressor(random_state=self.random_state, n_jobs=-1),
            rf_param_grid,
            cv=tscv,
            scoring='neg_mean_absolute_error',
            n_jobs=-1,
            verbose=1
        )
        
        rf_grid.fit(self.X_train, self.y_train)
        best_rf = rf_grid.best_estimator_
        
        models_to_train['random_forest'] = best_rf
        print(f"✓ Best RF params: {rf_grid.best_params_}")
        
        # 2. Gradient Boosting
        print("\n--- Training Gradient Boosting ---")
        gb_model = GradientBoostingRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            random_state=self.random_state
        )
        gb_model.fit(self.X_train, self.y_train)
        models_to_train['gradient_boosting'] = gb_model
        
        # 3. Extra Trees
        print("\n--- Training Extra Trees ---")
        et_model = ExtraTreesRegressor(
            n_estimators=200,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=self.random_state,
            n_jobs=-1
        )
        et_model.fit(self.X_train, self.y_train)
        models_to_train['extra_trees'] = et_model
        
        # 4. XGBoost (if available)
        if XGBOOST_AVAILABLE:
            print("\n--- Training XGBoost ---")
            xgb_model = xgb.XGBRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                n_jobs=-1
            )
            xgb_model.fit(self.X_train, self.y_train)
            models_to_train['xgboost'] = xgb_model
        
        # 5. HistGradientBoosting (if available)
        if HIST_GB_AVAILABLE:
            print("\n--- Training Histogram Gradient Boosting ---")
            hgb_model = HistGradientBoostingRegressor(
                max_iter=200,
                max_depth=6,
                learning_rate=0.1,
                random_state=self.random_state
            )
            hgb_model.fit(self.X_train, self.y_train)
            models_to_train['hist_gradient_boosting'] = hgb_model
        
        # 6. Ridge Regression with regularization
        print("\n--- Training Ridge Regression ---")
        ridge_model = Ridge(alpha=1.0, random_state=self.random_state)
        ridge_model.fit(self.X_train_scaled, self.y_train)
        models_to_train['ridge'] = ridge_model
        
        # Evaluate all models
        results = {}
        for name, model in models_to_train.items():
            if name == 'ridge':
                train_pred = model.predict(self.X_train_scaled)
                test_pred = model.predict(self.X_test_scaled)
            else:
                train_pred = model.predict(self.X_train)
                test_pred = model.predict(self.X_test)
            
            # Calculate metrics
            train_mae = mean_absolute_error(self.y_train, train_pred)
            test_mae = mean_absolute_error(self.y_test, test_pred)
            train_rmse = np.sqrt(mean_squared_error(self.y_train, train_pred))
            test_rmse = np.sqrt(mean_squared_error(self.y_test, test_pred))
            train_r2 = r2_score(self.y_train, train_pred)
            test_r2 = r2_score(self.y_test, test_pred)
            
            results[name] = {
                'train_r2': train_r2, 'test_r2': test_r2, 'test_mae': test_mae,
                'train_mae': train_mae, 'test_rmse': test_rmse
            }
            
            print(f"{name.upper()} Performance:")
            print(f"  Train - MAE: {train_mae:.2f}, RMSE: {train_rmse:.2f}, R²: {train_r2:.4f}")
            print(f"  Test  - MAE: {test_mae:.2f}, RMSE: {test_rmse:.2f}, R²: {test_r2:.4f}")
            
            # Save model
            self.models[name] = model
            with open(f'models/{name}_model.pkl', 'wb') as f:
                pickle.dump(model, f)
        
        return results
    
    def create_stacked_ensemble(self):
        """Create a stacked ensemble of the best models"""
        print("\n--- Creating Stacked Ensemble ---")
        
        if len(self.models) < 2:
            print("⚠ Need at least 2 models for stacking")
            return {}
        
        # Get predictions from all models
        train_preds = []
        test_preds = []
        model_names = []
        
        for name, model in self.models.items():
            if name == 'ridge':
                train_pred = model.predict(self.X_train_scaled)
                test_pred = model.predict(self.X_test_scaled)
            else:
                train_pred = model.predict(self.X_train)
                test_pred = model.predict(self.X_test)
            
            train_preds.append(train_pred)
            test_preds.append(test_pred)
            model_names.append(name)
        
        # Create stacking features
        X_train_stack = np.column_stack(train_preds)
        X_test_stack = np.column_stack(test_preds)
        
        # Train meta-learner (Ridge regression)
        meta_learner = Ridge(alpha=0.1, random_state=self.random_state)
        meta_learner.fit(X_train_stack, self.y_train)
        
        # Get stacked predictions
        train_pred_stack = meta_learner.predict(X_train_stack)
        test_pred_stack = meta_learner.predict(X_test_stack)
        
        # Calculate metrics
        train_mae = mean_absolute_error(self.y_train, train_pred_stack)
        test_mae = mean_absolute_error(self.y_test, test_pred_stack)
        train_rmse = np.sqrt(mean_squared_error(self.y_train, train_pred_stack))
        test_rmse = np.sqrt(mean_squared_error(self.y_test, test_pred_stack))
        train_r2 = r2_score(self.y_train, train_pred_stack)
        test_r2 = r2_score(self.y_test, test_pred_stack)
        
        print(f"STACKED ENSEMBLE Performance:")
        print(f"  Train - MAE: {train_mae:.2f}, RMSE: {train_rmse:.2f}, R²: {train_r2:.4f}")
        print(f"  Test  - MAE: {test_mae:.2f}, RMSE: {test_rmse:.2f}, R²: {test_r2:.4f}")
        
        # Save stacked model components
        stacked_info = {
            'meta_learner': meta_learner,
            'model_names': model_names
        }
        
        with open('models/stacked_ensemble.pkl', 'wb') as f:
            pickle.dump(stacked_info, f)
        
        self.models['stacked_ensemble'] = stacked_info
        
        return {
            'stacked_ensemble': {
                'train_r2': train_r2, 'test_r2': test_r2, 'test_mae': test_mae,
                'train_mae': train_mae, 'test_rmse': test_rmse
            }
        }
    
    def train_improved_lstm(self):
        """Train improved LSTM with better architecture"""
        if not KERAS_AVAILABLE:
            print("⚠ Skipping LSTM training - TensorFlow/Keras not available")
            return {}
        
        print("\n" + "=" * 60)
        print("TRAINING IMPROVED LSTM MODEL")
        print("=" * 60)
        
        # Prepare sequences with optimal length
        sequence_length = min(60, len(self.X_train) // 10)
        print(f"Using sequence length: {sequence_length}")
        
        # Create sequences
        X_train_seq, y_train_seq = self._create_sequences(
            self.X_train_scaled, self.y_train_scaled, sequence_length
        )
        X_test_seq, y_test_seq = self._create_sequences(
            self.X_test_scaled, self.y_test_scaled, sequence_length
        )
        
        print(f"✓ Training sequences shape: {X_train_seq.shape}")
        print(f"✓ Test sequences shape: {X_test_seq.shape}")
        
        # Build improved LSTM model
        model = Sequential([
            # First LSTM layer with dropout
            LSTM(128, return_sequences=True, 
                 input_shape=(sequence_length, self.X_train_scaled.shape[1]),
                 kernel_regularizer=l2(0.001)),
            Dropout(0.3),
            
            # Second LSTM layer
            LSTM(64, return_sequences=True, kernel_regularizer=l2(0.001)),
            Dropout(0.3),
            
            # Third LSTM layer
            LSTM(32, return_sequences=False, kernel_regularizer=l2(0.001)),
            Dropout(0.2),
            
            # Dense layers
            Dense(32, activation='relu', kernel_regularizer=l2(0.001)),
            Dropout(0.2),
            Dense(16, activation='relu'),
            Dense(1)
        ])
        
        # Compile with better optimizer settings
        model.compile(
            optimizer=Adam(learning_rate=0.001, clipnorm=1.0),
            loss='huber',  # More robust to outliers than MSE
            metrics=['mae']
        )
        
        # Enhanced callbacks
        callbacks = [
            EarlyStopping(
                monitor='val_loss', 
                patience=15, 
                restore_best_weights=True,
                min_delta=1e-4
            ),
            ReduceLROnPlateau(
                monitor='val_loss', 
                factor=0.5, 
                patience=8, 
                min_lr=1e-6,
                verbose=1
            )
        ]
        
        # Train model
        print("\n--- Training Improved LSTM ---")
        history = model.fit(
            X_train_seq, y_train_seq,
            validation_data=(X_test_seq, y_test_seq),
            epochs=100,
            batch_size=64,
            callbacks=callbacks,
            verbose=1
        )
        
        # Make predictions and evaluate
        lstm_pred_train = model.predict(X_train_seq, verbose=0)
        lstm_pred_test = model.predict(X_test_seq, verbose=0)
        
        # Transform back to original scale
        lstm_pred_train_orig = self.target_scaler.inverse_transform(lstm_pred_train).flatten()
        lstm_pred_test_orig = self.target_scaler.inverse_transform(lstm_pred_test).flatten()
        
        y_train_seq_orig = self.target_scaler.inverse_transform(y_train_seq.reshape(-1, 1)).flatten()
        y_test_seq_orig = self.target_scaler.inverse_transform(y_test_seq.reshape(-1, 1)).flatten()
        
        # Calculate metrics
        train_mae = mean_absolute_error(y_train_seq_orig, lstm_pred_train_orig)
        test_mae = mean_absolute_error(y_test_seq_orig, lstm_pred_test_orig)
        train_rmse = np.sqrt(mean_squared_error(y_train_seq_orig, lstm_pred_train_orig))
        test_rmse = np.sqrt(mean_squared_error(y_test_seq_orig, lstm_pred_test_orig))
        train_r2 = r2_score(y_train_seq_orig, lstm_pred_train_orig)
        test_r2 = r2_score(y_test_seq_orig, lstm_pred_test_orig)
        
        print(f"\nIMPROVED LSTM Performance:")
        print(f"  Train - MAE: {train_mae:.2f}, RMSE: {train_rmse:.2f}, R²: {train_r2:.4f}")
        print(f"  Test  - MAE: {test_mae:.2f}, RMSE: {test_rmse:.2f}, R²: {test_r2:.4f}")
        
        # Save model
        model.save('models/lstm_model.keras')
        self.models['improved_lstm'] = model
        
        return {
            'improved_lstm': {
                'train_r2': train_r2, 'test_r2': test_r2, 'test_mae': test_mae,
                'train_mae': train_mae, 'test_rmse': test_rmse
            }
        }
    
    def _create_sequences(self, X, y, sequence_length):
        """Create sequences for LSTM training"""
        sequences_X, sequences_y = [], []
        
        for i in range(len(X) - sequence_length):
            sequences_X.append(X[i:i + sequence_length])
            sequences_y.append(y[i + sequence_length])
        
        return np.array(sequences_X), np.array(sequences_y)
    
    def create_comprehensive_visualizations(self):
        """Create comprehensive visualizations"""
        print("\n" + "=" * 60)
        print("CREATING COMPREHENSIVE VISUALIZATIONS")
        print("=" * 60)
        
        # Model performance comparison
        if len(self.models) > 1:
            self._plot_model_comparison()
        
        # Feature importance analysis
        self._plot_feature_importance()
        
        # Residual analysis
        self._plot_residual_analysis()
        
        # Time series predictions
        self._plot_time_series_predictions()
    
    def _plot_model_comparison(self):
        """Plot comprehensive model comparison"""
        plt.figure(figsize=(20, 12))
        
        model_names = []
        test_r2_scores = []
        test_mae_scores = []
        predictions = {}
        
        # Get predictions from all models
        for name, model in self.models.items():
            if name == 'stacked_ensemble':
                continue  # Skip stacked ensemble for individual model comparison
            
            if name == 'ridge':
                test_pred = model.predict(self.X_test_scaled)
            elif name == 'improved_lstm':
                # Handle LSTM predictions differently
                sequence_length = min(60, len(self.X_train) // 10)
                X_test_seq, y_test_seq = self._create_sequences(
                    self.X_test_scaled, self.y_test_scaled, sequence_length
                )
                if len(X_test_seq) > 0:
                    test_pred_scaled = model.predict(X_test_seq, verbose=0)
                    test_pred = self.target_scaler.inverse_transform(test_pred_scaled).flatten()
                    # Align with original test set
                    test_pred_full = np.full(len(self.y_test), np.nan)
                    test_pred_full[sequence_length:] = test_pred
                    test_pred = test_pred_full
                else:
                    continue
            else:
                test_pred = model.predict(self.X_test)
            
            predictions[name] = test_pred
            
            # Calculate metrics (excluding NaN values for LSTM)
            valid_mask = ~np.isnan(test_pred)
            if valid_mask.sum() > 0:
                r2 = r2_score(self.y_test[valid_mask], test_pred[valid_mask])
                mae = mean_absolute_error(self.y_test[valid_mask], test_pred[valid_mask])
                
                model_names.append(name)
                test_r2_scores.append(r2)
                test_mae_scores.append(mae)
        
        # Create subplots
        plt.figure(figsize=(20, 15))
        gs = plt.GridSpec(3, 3)

        
        # 1. Model performance bar charts
        ax1 = plt.subplot(gs[0, 0])
        bars = ax1.bar(range(len(model_names)), test_r2_scores, color='skyblue', alpha=0.7)
        ax1.set_xlabel('Models')
        ax1.set_ylabel('R² Score')
        ax1.set_title('Model R² Scores Comparison')
        ax1.set_xticks(range(len(model_names)))
        ax1.set_xticklabels(model_names, rotation=45, ha='right')
        ax1.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, score in zip(bars, test_r2_scores):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                    f'{score:.3f}', ha='center', va='bottom', fontsize=9)
        
        ax2 = plt.subplot(gs[0, 1])
        bars = ax2.bar(range(len(model_names)), test_mae_scores, color='lightcoral', alpha=0.7)
        ax2.set_xlabel('Models')
        ax2.set_ylabel('MAE')
        ax2.set_title('Model MAE Comparison')
        ax2.set_xticks(range(len(model_names)))
        ax2.set_xticklabels(model_names, rotation=45, ha='right')
        ax2.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, score in zip(bars, test_mae_scores):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{score:.1f}', ha='center', va='bottom', fontsize=9)
        
        # 2. Scatter plots for best performing models
        best_models = sorted(zip(model_names, test_r2_scores), key=lambda x: x[1], reverse=True)[:3]
        
        for i, (name, _) in enumerate(best_models):
            ax = plt.subplot(gs[0, 2]) if i == 0 else plt.subplot(gs[1, i-1])
            
            pred = predictions[name]
            valid_mask = ~np.isnan(pred)
            
            if valid_mask.sum() > 0:
                ax.scatter(self.y_test[valid_mask], pred[valid_mask], alpha=0.6, s=20)
                ax.plot([self.y_test.min(), self.y_test.max()], 
                       [self.y_test.min(), self.y_test.max()], 'r--', lw=2)
                ax.set_xlabel('Actual AQI')
                ax.set_ylabel('Predicted AQI')
                ax.set_title(f'{name.replace("_", " ").title()} - Actual vs Predicted')
                ax.grid(True, alpha=0.3)
        
        # 3. Time series comparison
        ax_ts = plt.subplot(gs[1:, 2])
        
        # Plot actual values
        ax_ts.plot(range(len(self.y_test)), self.y_test.values, 
                  label='Actual', alpha=0.8, linewidth=2, color='black')
        
        # Plot predictions from top 3 models
        colors = ['blue', 'red', 'green']
        for i, (name, _) in enumerate(best_models):
            pred = predictions[name]
            valid_mask = ~np.isnan(pred)
            
            if valid_mask.sum() > 0:
                ax_ts.plot(range(len(pred)), pred, 
                          label=f'{name.replace("_", " ").title()}', 
                          alpha=0.7, linewidth=1.5, color=colors[i])
        
        ax_ts.set_xlabel('Time (Test Period)')
        ax_ts.set_ylabel('AQI')
        ax_ts.set_title('Time Series Predictions Comparison')
        ax_ts.legend()
        ax_ts.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('plots/comprehensive_model_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Comprehensive model comparison plot saved")
    
    def _plot_feature_importance(self):
        """Plot feature importance from tree-based models"""
        tree_models = ['random_forest', 'gradient_boosting', 'extra_trees']
        available_tree_models = [m for m in tree_models if m in self.models]
        
        if not available_tree_models:
            return
        
        plt.figure(figsize=(15, 10))
        
        for i, model_name in enumerate(available_tree_models):
            plt.subplot(2, 2, i + 1)
            
            model = self.models[model_name]
            importances = model.feature_importances_
            
            # Get top 15 features
            feature_importance_df = pd.DataFrame({
                'feature': self.feature_columns,
                'importance': importances
            }).sort_values('importance', ascending=True).tail(15)
            
            plt.barh(range(len(feature_importance_df)), feature_importance_df['importance'])
            plt.yticks(range(len(feature_importance_df)), feature_importance_df['feature'])
            plt.xlabel('Importance')
            plt.title(f'{model_name.replace("_", " ").title()} - Top 15 Features')
            plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('plots/feature_importance_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Feature importance comparison plot saved")
    
    def _plot_residual_analysis(self):
        """Plot residual analysis for model diagnostics"""
        best_model_name = max(self.models.keys(), 
                             key=lambda x: self._get_model_r2(x) if x != 'stacked_ensemble' else 0)
        
        if best_model_name == 'improved_lstm':
            return  # Skip residual analysis for LSTM due to sequence alignment
        
        model = self.models[best_model_name]
        
        if best_model_name == 'ridge':
            predictions = model.predict(self.X_test_scaled)
        else:
            predictions = model.predict(self.X_test)
        
        residuals = self.y_test - predictions
        
        plt.figure(figsize=(15, 10))
        
        # Residuals vs Predicted
        plt.subplot(2, 3, 1)
        plt.scatter(predictions, residuals, alpha=0.6)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted AQI')
        plt.ylabel('Residuals')
        plt.title('Residuals vs Predicted')
        plt.grid(True, alpha=0.3)
        
        # Residuals histogram
        plt.subplot(2, 3, 2)
        plt.hist(residuals, bins=30, alpha=0.7, edgecolor='black')
        plt.xlabel('Residuals')
        plt.ylabel('Frequency')
        plt.title('Residuals Distribution')
        plt.grid(True, alpha=0.3)
        
        # Q-Q plot
        from scipy import stats
        plt.subplot(2, 3, 3)
        stats.probplot(residuals, dist="norm", plot=plt)
        plt.title('Q-Q Plot (Normality Check)')
        plt.grid(True, alpha=0.3)
        
        # Residuals vs Time
        plt.subplot(2, 3, 4)
        plt.plot(range(len(residuals)), residuals, alpha=0.7)
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Time (Test Period)')
        plt.ylabel('Residuals')
        plt.title('Residuals vs Time')
        plt.grid(True, alpha=0.3)
        
        # Absolute residuals vs Predicted
        plt.subplot(2, 3, 5)
        plt.scatter(predictions, np.abs(residuals), alpha=0.6)
        plt.xlabel('Predicted AQI')
        plt.ylabel('|Residuals|')
        plt.title('Scale-Location Plot')
        plt.grid(True, alpha=0.3)
        
        # Summary statistics
        plt.subplot(2, 3, 6)
        stats_text = f"""
        Model: {best_model_name.replace('_', ' ').title()}
        
        Residual Statistics:
        Mean: {np.mean(residuals):.3f}
        Std: {np.std(residuals):.3f}
        Min: {np.min(residuals):.3f}
        Max: {np.max(residuals):.3f}
        
        MAE: {np.mean(np.abs(residuals)):.2f}
        RMSE: {np.sqrt(np.mean(residuals**2)):.2f}
        """
        plt.text(0.1, 0.5, stats_text, transform=plt.gca().transAxes, 
                fontsize=10, verticalalignment='center',
                bbox=dict(boxstyle='round', facecolor='lightgray', alpha=0.8))
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig('plots/residual_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Residual analysis plot saved")
    
    def _plot_time_series_predictions(self):
        """Plot detailed time series predictions"""
        best_model_name = max(self.models.keys(), 
                             key=lambda x: self._get_model_r2(x) if x != 'stacked_ensemble' else 0)
        
        model = self.models[best_model_name]
        
        if best_model_name == 'ridge':
            predictions = model.predict(self.X_test_scaled)
        elif best_model_name == 'improved_lstm':
            sequence_length = min(60, len(self.X_train) // 10)
            X_test_seq, _ = self._create_sequences(
                self.X_test_scaled, self.y_test_scaled, sequence_length
            )
            if len(X_test_seq) > 0:
                pred_scaled = model.predict(X_test_seq, verbose=0)
                predictions = self.target_scaler.inverse_transform(pred_scaled).flatten()
                # Align with test set
                pred_full = np.full(len(self.y_test), np.nan)
                pred_full[sequence_length:] = predictions
                predictions = pred_full
            else:
                return
        else:
            predictions = model.predict(self.X_test)
        
        plt.figure(figsize=(20, 10))
        
        # Full time series
        plt.subplot(2, 1, 1)
        plt.plot(range(len(self.y_test)), self.y_test.values, 
                label='Actual', alpha=0.8, linewidth=2, color='black')
        
        valid_mask = ~np.isnan(predictions)
        plt.plot(range(len(predictions)), predictions, 
                label=f'Predicted ({best_model_name.replace("_", " ").title()})', 
                alpha=0.7, linewidth=1.5, color='red')
        
        plt.xlabel('Time (Test Period)')
        plt.ylabel('AQI')
        plt.title(f'Full Time Series Prediction - {best_model_name.replace("_", " ").title()}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Zoomed view (first 100 points)
        plt.subplot(2, 1, 2)
        zoom_length = min(100, len(self.y_test))
        plt.plot(range(zoom_length), self.y_test.values[:zoom_length], 
                label='Actual', alpha=0.8, linewidth=2, color='black', marker='o', markersize=3)
        plt.plot(range(zoom_length), predictions[:zoom_length], 
                label=f'Predicted ({best_model_name.replace("_", " ").title()})', 
                alpha=0.7, linewidth=1.5, color='red', marker='s', markersize=3)
        
        plt.xlabel('Time (First 100 Test Points)')
        plt.ylabel('AQI')
        plt.title('Detailed View - First 100 Predictions')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('plots/time_series_predictions.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Time series predictions plot saved")
    
    def _get_model_r2(self, model_name):
        """Helper function to get model R2 score"""
        if model_name not in self.models:
            return 0
        
        model = self.models[model_name]
        
        try:
            if model_name == 'ridge':
                predictions = model.predict(self.X_test_scaled)
            elif model_name == 'improved_lstm':
                sequence_length = min(60, len(self.X_train) // 10)
                X_test_seq, y_test_seq = self._create_sequences(
                    self.X_test_scaled, self.y_test_scaled, sequence_length
                )
                if len(X_test_seq) > 0:
                    pred_scaled = model.predict(X_test_seq, verbose=0)
                    predictions = self.target_scaler.inverse_transform(pred_scaled).flatten()
                    y_true = self.target_scaler.inverse_transform(y_test_seq.reshape(-1, 1)).flatten()
                    return r2_score(y_true, predictions)
                else:
                    return 0
            else:
                predictions = model.predict(self.X_test)
            
            return r2_score(self.y_test, predictions)
        except:
            return 0
    
    def save_comprehensive_results(self, all_results):
        """Save comprehensive training results"""
        print("\n" + "=" * 60)
        print("SAVING COMPREHENSIVE RESULTS")
        print("=" * 60)
        
        # Save detailed results
        with open('models/comprehensive_training_results.txt', 'w', encoding='utf-8') as f:
            f.write("COMPREHENSIVE AQI PREDICTION MODEL TRAINING RESULTS\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"Dataset: {self.data_path}\n")
            f.write(f"Total samples: {len(self.data)}\n")
            f.write(f"Features used: {len(self.feature_columns)}\n")
            f.write(f"Target variable: {self.target}\n")
            f.write(f"Training samples: {len(self.X_train)}\n")
            f.write(f"Test samples: {len(self.X_test)}\n\n")
            
            f.write("FEATURE ENGINEERING SUMMARY:\n")
            f.write("-" * 40 + "\n")
            f.write("✓ Cyclical encoding for temporal features\n")
            f.write("✓ Multiple lag features (1, 2, 3, 7, 14, 30 days)\n")
            f.write("✓ Rolling statistics (mean, std, min, max)\n")
            f.write("✓ Interaction features between pollutants\n")
            f.write("✓ Rate of change features\n")
            f.write("✓ Seasonal indicators\n")
            f.write("✓ Outlier handling with IQR capping\n")
            f.write("✓ Feature selection based on correlation\n\n")
            
            f.write("MODEL PERFORMANCE SUMMARY:\n")
            f.write("-" * 40 + "\n")
            
            # Sort models by test R2 score
            sorted_results = sorted(all_results.items(), 
                                  key=lambda x: x[1].get('test_r2', 0), reverse=True)
            
            for model_name, metrics in sorted_results:
                f.write(f"\n{model_name.upper().replace('_', ' ')}:\n")
                f.write(f"  Train R²: {metrics.get('train_r2', 0):.4f}\n")
                f.write(f"  Test R²:  {metrics.get('test_r2', 0):.4f}\n")
                f.write(f"  Train MAE: {metrics.get('train_mae', 0):.2f}\n")
                f.write(f"  Test MAE:  {metrics.get('test_mae', 0):.2f}\n")
                f.write(f"  Test RMSE: {metrics.get('test_rmse', 0):.2f}\n")
            
            f.write(f"\nBEST MODEL: {sorted_results[0][0].upper().replace('_', ' ')}\n")
            f.write(f"Best Test R²: {sorted_results[0][1].get('test_r2', 0):.4f}\n")
            f.write(f"Best Test MAE: {sorted_results[0][1].get('test_mae', 0):.2f}\n")
            
            f.write("\nRECOMMENDATIONS FOR DEPLOYMENT:\n")
            f.write("-" * 40 + "\n")
            f.write("1. Use the best performing model for production\n")
            f.write("2. Implement ensemble prediction for better stability\n")
            f.write("3. Retrain models monthly with new data\n")
            f.write("4. Monitor prediction accuracy in production\n")
            f.write("5. Set up alerts for unusual prediction patterns\n")
        
        # Save feature list and model info
        model_info = {
            'feature_columns': self.feature_columns,
            'target_column': self.target,
            'best_model': sorted_results[0][0],
            'feature_scaler_type': 'RobustScaler',
            'target_scaler_type': 'RobustScaler',
            'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        with open('models/model_info.pkl', 'wb') as f:
            pickle.dump(model_info, f)
        # Save the selected feature list
        with open('models/feature_list.pkl', 'wb') as f:
            pickle.dump(self.feature_columns, f)

        print("✓ Comprehensive training results saved")
        print("✓ Model information saved")
        
        # Print summary
        print(f"\nTRAINING SUMMARY:")
        print("-" * 50)
        print(f"Best performing model: {sorted_results[0][0].upper().replace('_', ' ')}")
        print(f"Test R² Score: {sorted_results[0][1].get('test_r2', 0):.4f}")
        print(f"Test MAE: {sorted_results[0][1].get('test_mae', 0):.2f}")
        print(f"Test RMSE: {sorted_results[0][1].get('test_rmse', 0):.2f}")
        
        return sorted_results[0][0]  # Return best model name
    
    def train_all_models(self):
        """Main comprehensive training pipeline"""
        print("🚀 Starting Comprehensive AQI Model Training Pipeline")
        print("=" * 70)
        
        # Load and prepare data
        if not self.load_and_prepare_data():
            return
        
        # Prepare features and target
        self.prepare_features_and_target()
        
        # Split and scale data
        self.split_and_scale_data()
        
        # Train ensemble models
        ensemble_results = self.train_ensemble_models()
        
        # Create stacked ensemble
        stacked_results = self.create_stacked_ensemble()
        
        # Train improved LSTM
        lstm_results = self.train_improved_lstm()
        
        # Combine all results
        all_results = {**ensemble_results, **stacked_results, **lstm_results}
        
        # Create visualizations
        self.create_comprehensive_visualizations()
        
        # Save results
        best_model = self.save_comprehensive_results(all_results)
        
        print(f"\n🎉 COMPREHENSIVE MODEL TRAINING COMPLETED SUCCESSFULLY!")
        print(f"🏆 Best Model: {best_model.upper().replace('_', ' ')}")
        print("=" * 70)
        
        return best_model

# Main execution
if __name__ == "__main__":
    # Initialize improved trainer
    trainer = ImprovedAQIModelTrainer('processed_aqi_data.csv')
    
    # Train all models
    best_model = trainer.train_all_models()
    
    print(f"\n📋 TRAINING COMPLETE - NEXT STEPS:")
    print("-" * 40)
    print("1. Check 'models/' folder for saved models")
    print("2. Review 'plots/' folder for visualizations")
    print("3. Use the best model for predictions")
    print("4. Monitor model performance in production")
    print(f"5. Best model to use: {best_model}")