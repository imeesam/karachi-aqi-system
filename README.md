# Karachi AQI Intelligence

End-to-end Air Quality Index prediction system for Karachi, forecasting AQI for the next three days through automated data collection, model training, and prediction serving.

## Overview

This project automates the complete AQI prediction pipeline:

- **Hourly data collection** from Open-Meteo API for Karachi's coordinates (24.86°N, 67.00°E)
- **Daily model training** using XGBoost, Random Forest, Ridge Regression, and MLP neural networks
- **3-day AQI forecasts** generated hourly using the latest trained models
- **Predictions stored on Hugging Face** for easy access and versioning

## Project Structure

```
karachi-aqi-system/
├── app.py                          # Streamlit dashboard interface
├── daily_train.py                  # Daily model training pipeline
├── hourly_predict.py               # Hourly prediction execution
├── requirements.txt                # Python dependencies
├── .github/
│   └── workflows/
│       └── hourly_prediction.yml   # GitHub Actions workflow (runs hourly)
└── AQI_predict-1.pdf               # Project presentation
```

## Key Features

| Feature | Description |
|---------|-------------|
| **Hourly Pipeline** | Automated AQI data collection every hour via GitHub Actions |
| **3-Day Forecasts** | AI-powered predictions using ensemble ML models |
| **Real-time Dashboard** | Interactive Streamlit interface with current AQI and trends |
| **Model Explainability** | SHAP/LIME integration for prediction interpretability |
| **Serverless Deployment** | Fully serverless on Hugging Face and Streamlit Cloud |

## Technologies

- **Data Source**: Open-Meteo API (free, no-auth required)
- **ML Frameworks**: Scikit-learn, XGBoost, PyTorch, TensorFlow
- **Orchestration**: GitHub Actions (hourly), cron-based scheduling
- **Deployment**: Hugging Face Model Hub, Streamlit Cloud
- **Dashboard**: Streamlit with Plotly visualizations

## How It Works

1. **Hourly Step**: Fetch current PM2.5 and AQI from Open-Meteo API for Karachi
2. **Feature Engineering**: Create time-based features (hour, day-of-week, month) and lag features
3. **Daily Training**: Train multiple regression models on historical data to predict next 3 days
4. **Prediction**: Load latest models from Hugging Face and generate 3-day AQI forecasts
5. **Dashboard**: Serve current AQI and forecasts through interactive Streamlit interface

## Running Locally

```bash
# Install dependencies
pip install -r requirements.txt

# Run the dashboard
streamlit run app.py

# Run hourly prediction manually
python hourly_predict.py

# Run daily training
python daily_train.py
```

## GitHub Actions

The `.github/workflows/hourly_prediction.yml` workflow runs `hourly_predict.py` automatically every hour at minute 0. It can also be triggered manually from the GitHub Actions tab.

## Output

Predictions are uploaded to Hugging Face model repository `imeesam/karachi-aqi-predictor` and include:
- Current AQI and PM2.5 values
- 3-day ahead predictions (day1, day2, day3)
- Model metadata and feature columns
- Timestamped prediction files