import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
from sklearn.impute import KNNImputer
from sklearn.preprocessing import RobustScaler, StandardScaler
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Create directories if they don't exist
os.makedirs('data', exist_ok=True)
os.makedirs('plots', exist_ok=True)

print("Processing AQI dataset...")
print("=" * 50)

# ===== 1. DATA LOADING =====
def load_aqi_data(file_path):
    """Load and perform initial data inspection"""
    try:
        # Load the dataset
        df = pd.read_csv(file_path)
        print(f"✓ Data loaded successfully with {len(df)} rows and {len(df.columns)} columns")
        
        # Display basic info
        print(f"✓ Columns found: {list(df.columns)}")
        print(f"✓ Data types:\n{df.dtypes}")
        
        return df
    except FileNotFoundError:
        print("❌ File not found. Please check the file path.")
        return None
    except Exception as e:
        print(f"❌ Error loading data: {str(e)}")
        return None

# Load your data (replace with your actual file path)
df = load_aqi_data("aqi.csv")  # Replace with your actual file path

if df is None:
    print("Exiting due to data loading error.")
    exit()

# ===== 2. DATA EXPLORATION =====
print("\n== DATA EXPLORATION ==")
print(f"Dataset shape: {df.shape}")
print(f"\nFirst 5 rows:")
print(df.head())
print(f"\nLast 5 rows:")
print(df.tail())

# Check data types and basic statistics
print(f"\nBasic Statistics:")
print(df.describe())

# ===== 3. DATE PROCESSING =====
print("\n== DATE PROCESSING ==")

# Convert Date column to datetime
if 'Date' in df.columns:
    # Handle different date formats that might exist in your data
    df['Date'] = pd.to_datetime(df['Date'], format='%d-%m-%Y', errors='coerce')
    
    # Check for any dates that couldn't be parsed
    invalid_dates = df['Date'].isnull().sum()
    if invalid_dates > 0:
        print(f"⚠️ Found {invalid_dates} invalid dates - these will be handled later")
    
    print(f"✓ Date range: {df['Date'].min()} to {df['Date'].max()}")
    
    # Extract temporal features
    df['Year'] = df['Date'].dt.year
    df['Month'] = df['Date'].dt.month
    df['Day'] = df['Date'].dt.day
    df['DayOfWeek'] = df['Date'].dt.dayofweek  # 0=Monday, 6=Sunday
    df['IsWeekend'] = df['DayOfWeek'].apply(lambda x: 1 if x >= 5 else 0)
    
    # Create season categories
    df['Season'] = df['Month'].apply(lambda m: 
        'Winter' if m in [12, 1, 2] else
        'Spring' if m in [3, 4, 5] else
        'Summer' if m in [6, 7, 8] else
        'Autumn')
    
    # Create quarter
    df['Quarter'] = df['Month'].apply(lambda m: 
        1 if m in [1, 2, 3] else
        2 if m in [4, 5, 6] else
        3 if m in [7, 8, 9] else 4)
    
    print("✓ Temporal features extracted: Year, Month, Day, DayOfWeek, IsWeekend, Season, Quarter")

# ===== 4. MISSING VALUES ANALYSIS =====
print("\n== MISSING VALUES ANALYSIS ==")

# Identify all pollutant columns
pollutant_cols = ['AQI', 'CO', 'PM10', 'PM2.5', 'NO2', 'O3', 'SO2']
existing_pollutant_cols = [col for col in pollutant_cols if col in df.columns]

print(f"✓ Pollutant columns found: {existing_pollutant_cols}")

# Check missing values
missing_values = df[existing_pollutant_cols].isnull().sum()
missing_percentage = (missing_values / len(df)) * 100

missing_df = pd.DataFrame({
    'Missing_Count': missing_values,
    'Missing_Percentage': missing_percentage.round(2)
})

print("\nMissing Values Summary:")
print(missing_df)

# Visualize missing values pattern
if missing_values.sum() > 0:
    plt.figure(figsize=(12, 6))
    missing_matrix = df[existing_pollutant_cols].isnull()
    sns.heatmap(missing_matrix, yticklabels=False, cbar=True, cmap='viridis')
    plt.title('Missing Values Pattern')
    plt.tight_layout()
    plt.savefig('plots/missing_values_pattern.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Missing values pattern saved to plots/missing_values_pattern.png")

# ===== 5. MISSING VALUES IMPUTATION =====
print("\n== HANDLING MISSING VALUES ==")

if missing_values.sum() > 0:
    print("Applying advanced missing value imputation...")
    
    # Step 1: Forward fill and backward fill for small gaps (up to 3 consecutive missing values)
    for col in existing_pollutant_cols:
        # Forward fill
        df[col] = df[col].fillna(method='ffill', limit=2)
        # Backward fill
        df[col] = df[col].fillna(method='bfill', limit=2)
    
    # Step 2: Use KNN imputation for remaining missing values
    remaining_missing = df[existing_pollutant_cols].isnull().sum().sum()
    if remaining_missing > 0:
        print(f"Applying KNN imputation for {remaining_missing} remaining missing values...")
        
        # Prepare data for KNN imputation (include temporal features)
        impute_features = existing_pollutant_cols + ['Month', 'DayOfWeek', 'IsWeekend']
        impute_df = df[impute_features].copy()
        
        # Apply KNN imputation
        imputer = KNNImputer(n_neighbors=5, weights='distance')
        imputed_data = imputer.fit_transform(impute_df)
        
        # Replace only the pollutant columns with imputed data
        df[existing_pollutant_cols] = imputed_data[:, :len(existing_pollutant_cols)]
        
        print("✓ KNN imputation completed")
    
    # Final check
    final_missing = df[existing_pollutant_cols].isnull().sum().sum()
    if final_missing == 0:
        print("✓ All missing values successfully handled")
    else:
        print(f"⚠️ {final_missing} missing values remain")
else:
    print("✓ No missing values found")

# ===== 6. OUTLIER DETECTION AND TREATMENT =====
print("\n== OUTLIER DETECTION AND TREATMENT ==")

# Function to detect outliers using IQR method
def detect_outliers_iqr(data, column, factor=1.5):
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - factor * IQR
    upper_bound = Q3 + factor * IQR
    outliers = data[(data[column] < lower_bound) | (data[column] > upper_bound)]
    return len(outliers), lower_bound, upper_bound

# Function to detect outliers using Z-score method
def detect_outliers_zscore(data, column, threshold=3):
    z_scores = np.abs(stats.zscore(data[column]))
    outliers = data[z_scores > threshold]
    return len(outliers)

# Analyze outliers for each pollutant
outliers_summary = {}
for col in existing_pollutant_cols:
    iqr_outliers, lower_bound, upper_bound = detect_outliers_iqr(df, col)
    zscore_outliers = detect_outliers_zscore(df, col)
    
    outliers_summary[col] = {
        'IQR_outliers': iqr_outliers,
        'IQR_percentage': (iqr_outliers / len(df)) * 100,
        'ZScore_outliers': zscore_outliers,
        'ZScore_percentage': (zscore_outliers / len(df)) * 100,
        'lower_bound': lower_bound,
        'upper_bound': upper_bound
    }

print("Outliers Summary:")
for col, stats_dict in outliers_summary.items():
    print(f"{col}: IQR={stats_dict['IQR_outliers']} ({stats_dict['IQR_percentage']:.1f}%), "
          f"Z-Score={stats_dict['ZScore_outliers']} ({stats_dict['ZScore_percentage']:.1f}%)")

# Visualize outliers using box plots
plt.figure(figsize=(15, 10))
for i, col in enumerate(existing_pollutant_cols):
    plt.subplot(3, 3, i+1)
    plt.boxplot(df[col], patch_artist=True)
    plt.title(f'{col} - Outliers')
    plt.ylabel('Value')
plt.tight_layout()
plt.savefig('plots/outliers_boxplot.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Outliers visualization saved to plots/outliers_boxplot.png")

# Apply mild outlier treatment (cap extreme values only)
print("Applying conservative outlier treatment...")
for col in existing_pollutant_cols:
    # Use IQR method with a more conservative factor of 3
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 3 * IQR
    upper_bound = Q3 + 3 * IQR
    
    # Cap only extreme outliers
    original_min, original_max = df[col].min(), df[col].max()
    df[col] = df[col].clip(lower=max(0, lower_bound), upper=upper_bound)
    
    if df[col].min() != original_min or df[col].max() != original_max:
        print(f"  {col}: Capped extreme values")

# ===== 7. DATA DISTRIBUTION ANALYSIS =====
print("\n== DATA DISTRIBUTION ANALYSIS ==")

# Plot distributions
plt.figure(figsize=(15, 12))
for i, col in enumerate(existing_pollutant_cols):
    plt.subplot(3, 3, i+1)
    
    # Histogram with KDE
    plt.hist(df[col], bins=30, alpha=0.7, density=True, edgecolor='black')
    
    # Add KDE curve
    from scipy.stats import gaussian_kde
    kde = gaussian_kde(df[col])
    x_range = np.linspace(df[col].min(), df[col].max(), 100)
    plt.plot(x_range, kde(x_range), 'r-', linewidth=2)
    
    plt.title(f'{col} Distribution')
    plt.xlabel('Value')
    plt.ylabel('Density')

plt.tight_layout()
plt.savefig('plots/pollutant_distributions.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Distribution plots saved to plots/pollutant_distributions.png")

# ===== 8. FEATURE ENGINEERING =====
print("\n== FEATURE ENGINEERING ==")

# 8.1 Rolling averages (moving averages)
print("Creating rolling averages...")
rolling_windows = [3, 7, 15, 30]
for window in rolling_windows:
    for col in existing_pollutant_cols:
        df[f'{col}_rolling_{window}d'] = df[col].rolling(window=window, min_periods=1).mean()

# 8.2 Lag features (previous day values)
print("Creating lag features...")
lag_periods = [1, 2, 7]  # 1 day, 2 days, 1 week ago
for lag in lag_periods:
    for col in existing_pollutant_cols:
        df[f'{col}_lag_{lag}d'] = df[col].shift(lag)

# 8.3 Pollutant ratios and relationships
print("Creating pollutant ratios...")
if 'PM2.5' in df.columns and 'PM10' in df.columns:
    df['PM_ratio'] = df['PM2.5'] / df['PM10'].replace(0, np.nan)
    df['PM_ratio'] = df['PM_ratio'].fillna(df['PM_ratio'].median())

if 'NO2' in df.columns and 'O3' in df.columns:
    df['NO2_O3_ratio'] = df['NO2'] / df['O3'].replace(0, np.nan)
    df['NO2_O3_ratio'] = df['NO2_O3_ratio'].fillna(df['NO2_O3_ratio'].median())

# 8.4 Rate of change (day-to-day changes)
print("Creating rate of change features...")
for col in existing_pollutant_cols:
    df[f'{col}_change'] = df[col].diff().fillna(0)
    df[f'{col}_pct_change'] = df[col].pct_change().fillna(0)

# 8.5 AQI categorization
print("Creating AQI categories...")
def categorize_aqi(aqi):
    if pd.isna(aqi):
        return 'Unknown'
    elif aqi <= 50:
        return 'Good'
    elif aqi <= 100:
        return 'Moderate'
    elif aqi <= 150:
        return 'Unhealthy for Sensitive Groups'
    elif aqi <= 200:
        return 'Unhealthy'
    elif aqi <= 300:
        return 'Very Unhealthy'
    else:
        return 'Hazardous'

if 'AQI' in df.columns:
    df['AQI_Category'] = df['AQI'].apply(categorize_aqi)
    
    # Create binary features for each category
    for category in df['AQI_Category'].unique():
        if category != 'Unknown':
            df[f'AQI_is_{category.replace(" ", "_")}'] = (df['AQI_Category'] == category).astype(int)

print("✓ Feature engineering completed")

# ===== 9. CORRELATION ANALYSIS =====
print("\n== CORRELATION ANALYSIS ==")

# Calculate correlation matrix
correlation_matrix = df[existing_pollutant_cols].corr()
print("Pollutant correlation matrix:")
print(correlation_matrix.round(3))

# Visualize correlation matrix
plt.figure(figsize=(12, 10))
mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', vmin=-1, vmax=1,
            center=0, square=True, mask=mask, fmt='.2f')
plt.title('Pollutant Correlation Matrix')
plt.tight_layout()
plt.savefig('plots/correlation_matrix.png', dpi=300, bbox_inches='tight')
plt.close()
print("✓ Correlation matrix saved to plots/correlation_matrix.png")

# Find highly correlated pairs
high_corr_pairs = []
for i in range(len(correlation_matrix.columns)):
    for j in range(i+1, len(correlation_matrix.columns)):
        corr_value = correlation_matrix.iloc[i, j]
        if abs(corr_value) > 0.7:  # High correlation threshold
            high_corr_pairs.append((correlation_matrix.columns[i], 
                                  correlation_matrix.columns[j], 
                                  corr_value))

if high_corr_pairs:
    print("\nHighly correlated pollutant pairs (|r| > 0.7):")
    for pair in high_corr_pairs:
        print(f"  {pair[0]} - {pair[1]}: {pair[2]:.3f}")

# ===== 10. TEMPORAL PATTERN ANALYSIS =====
print("\n== TEMPORAL PATTERN ANALYSIS ==")

# Monthly patterns
monthly_avg = df.groupby('Month')[existing_pollutant_cols].mean()
print("Monthly averages:")
print(monthly_avg.round(2))

# Plot monthly patterns
if 'AQI' in existing_pollutant_cols:
    plt.figure(figsize=(12, 6))
    monthly_avg['AQI'].plot(kind='bar', color='skyblue', edgecolor='black')
    plt.title('Monthly Average AQI')
    plt.xlabel('Month')
    plt.ylabel('AQI Value')
    plt.xticks(range(12), ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 
                          'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'], rotation=45)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('plots/monthly_aqi.png', dpi=300, bbox_inches='tight')
    plt.close()

# Weekly patterns
weekly_avg = df.groupby('DayOfWeek')[existing_pollutant_cols].mean()
print("\nWeekly averages:")
print(weekly_avg.round(2))

# Plot weekly patterns
if 'AQI' in existing_pollutant_cols:
    plt.figure(figsize=(12, 6))
    weekly_avg['AQI'].plot(kind='bar', color='lightgreen', edgecolor='black')
    plt.title('Day of Week Average AQI')
    plt.xlabel('Day of Week')
    plt.ylabel('AQI Value')
    plt.xticks(range(7), ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'], rotation=45)
    plt.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig('plots/weekly_aqi.png', dpi=300, bbox_inches='tight')
    plt.close()

# Seasonal patterns
seasonal_avg = df.groupby('Season')[existing_pollutant_cols].mean()
print("\nSeasonal averages:")
print(seasonal_avg.round(2))

print("✓ Temporal analysis completed")

# ===== 11. TREND ANALYSIS =====
print("\n== TREND ANALYSIS ==")

# Time series plot
if 'AQI' in existing_pollutant_cols:
    plt.figure(figsize=(15, 8))
    plt.plot(df['Date'], df['AQI'], linewidth=0.8, alpha=0.7)
    plt.plot(df['Date'], df['AQI_rolling_30d'], linewidth=2, color='red', label='30-day average')
    plt.title('AQI Trend Over Time')
    plt.xlabel('Date')
    plt.ylabel('AQI Value')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('plots/aqi_trend.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ AQI trend plot saved to plots/aqi_trend.png")

# ===== 12. DATA QUALITY ASSESSMENT =====
print("\n== DATA QUALITY ASSESSMENT ==")

# Check for any remaining issues
print("Final data quality check:")
print(f"✓ Total records: {len(df)}")
print(f"✓ Date range: {df['Date'].min()} to {df['Date'].max()}")
print(f"✓ Missing values in main pollutants: {df[existing_pollutant_cols].isnull().sum().sum()}")

# Statistical summary
print("\nFinal statistical summary:")
print(df[existing_pollutant_cols].describe().round(2))

# ===== 13. SAVE PROCESSED DATA =====
print("\n== SAVING PROCESSED DATA ==")

# Select final columns for the processed dataset
basic_cols = ['Date'] + existing_pollutant_cols
temporal_cols = ['Year', 'Month', 'Day', 'DayOfWeek', 'IsWeekend', 'Season', 'Quarter']
rolling_cols = [col for col in df.columns if '_rolling_' in col and '_7d' in col]  # Keep 7-day rolling averages
lag_cols = [col for col in df.columns if '_lag_1d' in col]  # Keep 1-day lag features
ratio_cols = [col for col in df.columns if '_ratio' in col]
change_cols = [col for col in df.columns if '_change' in col and 'pct' not in col]  # Keep absolute changes
category_cols = [col for col in df.columns if 'AQI_' in col and ('Category' in col or 'is_' in col)]

# Combine all important columns
final_columns = basic_cols + temporal_cols + rolling_cols + lag_cols + ratio_cols + change_cols + category_cols

# Create final dataframe
final_df = df[final_columns].copy()

# Save the processed data
final_df.to_csv('data/aqi_processed.csv', index=False)
print(f"✓ Processed data saved: {len(final_df)} records with {len(final_df.columns)} features")

# Save a summary report
with open('data/preprocessing_report.txt', 'w') as f:
    f.write("AQI DATA PREPROCESSING REPORT\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"Original dataset: {df.shape[0]} rows, {len(existing_pollutant_cols)} pollutants\n")
    f.write(f"Final dataset: {len(final_df)} rows, {len(final_df.columns)} features\n")
    f.write(f"Date range: {df['Date'].min()} to {df['Date'].max()}\n\n")
    f.write("Features created:\n")
    f.write(f"- Temporal features: {len(temporal_cols)}\n")
    f.write(f"- Rolling averages: {len(rolling_cols)}\n")
    f.write(f"- Lag features: {len(lag_cols)}\n")
    f.write(f"- Ratio features: {len(ratio_cols)}\n")
    f.write(f"- Change features: {len(change_cols)}\n")
    f.write(f"- Category features: {len(category_cols)}\n")

print("✓ Preprocessing report saved to data/preprocessing_report.txt")

# ===== 14. FINAL SUMMARY =====
print("\n" + "=" * 60)
print("PREPROCESSING COMPLETED SUCCESSFULLY!")
print("=" * 60)
print(f"📊 Final dataset: {len(final_df)} rows × {len(final_df.columns)} columns")
print(f"📅 Date range: {df['Date'].min().strftime('%Y-%m-%d')} to {df['Date'].max().strftime('%Y-%m-%d')}")
print(f"📁 Files saved:")
print(f"   - data/aqi_processed.csv")
print(f"   - data/preprocessing_report.txt")
print(f"   - plots/ (multiple visualization files)")
print("\n🎯 Your data is now ready for machine learning modeling!")

# Display sample of final data
print("\nSample of processed data:")
print(final_df.head())
print(f"\nFinal columns: {list(final_df.columns)}")