# 🌫️ Air Quality Index (AQI) Prediction System

## 📌 Overview
The **AQI Prediction System** is a machine learning project designed to predict the **Air Quality Index** based on historical and environmental data.  
By analyzing pollutant levels and meteorological parameters, the model provides accurate AQI forecasts, helping individuals and authorities take preventive measures against air pollution.

---

## 🎯 Objectives
- Collect and preprocess air quality and weather datasets.
- Train machine learning models to predict AQI values.
- Provide AQI category classification (Good, Moderate, Poor, etc.).
- Enable insights for environmental planning and public health awareness.

---

## 🛠️ Features
- **Data Preprocessing**: Cleaning, handling missing values, and feature engineering.
- **Exploratory Data Analysis (EDA)**: Visual insights into pollutant trends and correlations.
- **Model Training**: Implementation of algorithms like Linear Regression, Random Forest, and XGBoost.
- **AQI Categorization**: Classifies AQI according to official standards.
- **Performance Evaluation**: Model accuracy and error metrics.
- **Interactive Interface** *(if applicable)*: User-friendly prediction system.

---

## 📂 Project Structure
```plaintext
📁 AQI-Prediction
│-- 📄 README.md
│-- 📄 app.log
│-- 📄 app.py
│-- 📄 aqi.csv
│-- 📄 data_summary_statistics.csv
│-- 📄 process_data_original.py
│-- 📄 processed_aqi_data.csv
│-- 📄 train_aqi_models.py
│-- 📂 models/
│-- 📂 plots/
│-- 📂 static/
│-- 📂 templates/

```

---

## 📊 Dataset
**Source**: Publicly available air quality and weather datasets *(e.g., Kaggle, government APIs)*.

**Attributes**:
- PM2.5, PM10  
- NO₂, SO₂, CO, O₃  
- Temperature, Humidity, Wind Speed  
- AQI *(Target Variable)*

---

## 📈 Model Evaluation
- **Metrics Used**: RMSE, MAE, R² Score.  
- **Best Model**: Random Forest *(Example: R² = 0.92, RMSE = 12.3)*.  
- **Visualization**:
  - Scatter plots  
  - AQI trend analysis  
  - Feature importance graphs  

---

## 🧮 How AQI is Calculated
The AQI for a pollutant is calculated using the following formula:

I 
p
​
 = 
C 
high
​
 −C 
low
​
 
I 
high
​
 −I 
low
​
 
​
 ×(C 
p
​
 −C 
low
​
 )+I 
low
​


Where:
- \(I_p\) = AQI for pollutant \(p\)  
- \(C_p\) = Concentration of pollutant \(p\)  
- \(C_{high}\) = Upper limit concentration  
- \(C_{low}\) = Lower limit concentration  
- \(I_{high}\) = AQI value corresponding to \(C_{high}\)  
- \(I_{low}\) = AQI value corresponding to \(C_{low}\)  

---

## 🚀 Future Enhancements
- Integrate **real-time AQI API** for live predictions.
- Build a **web-based dashboard** for public access.
- Add **deep learning models** for better accuracy.

---

## 🤝 Contributing
- Contributions are welcome!
- If you’d like to improve the model or add new features, feel free to fork the repository and create a pull request.
