# ⚡ Smart Energy Monitor

### Household Electricity Forecasting and Anomaly Detection Using Machine Learning

## Overview

Smart Energy Monitor is a Machine Learning project that analyzes household electricity consumption, predicts future energy usage, and identifies unusual consumption patterns.

The project uses historical electricity consumption data and implements two Machine Learning models:

- **XGBoost Regressor:** Forecasts electricity consumption.
- **Isolation Forest:** Detects unusual electricity consumption patterns.

An interactive dashboard built using Streamlit brings both models together.

## Features

- Electricity consumption data cleaning and preprocessing.
- Exploratory Data Analysis (EDA).
- Time-based and lag-based feature engineering.
- Hourly electricity consumption visualization.
- Next-hour electricity consumption forecasting.
- Anomaly detection and visualization.
- Actual vs predicted consumption comparison.
- Interactive Streamlit dashboard.

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- XGBoost
- Streamlit
- Joblib
- Jupyter Notebook

## Machine Learning Models

### 1. XGBoost Regressor

Used to predict hourly household electricity consumption based on historical consumption patterns, time features, lag features and rolling averages.

**Test performance:**

| Metric | Result |
|---|---:|
| MAE | 0.3344 kW |
| RMSE | 0.4828 kW |
| R² Score | 0.5957 |

### 2. Isolation Forest

Used for unsupervised anomaly detection to identify unusual electricity consumption patterns.

- Contamination parameter: 0.02
- Total observations analyzed: 34,171
- Anomalies detected: 684

The detected anomalies are potential unusual readings and are not necessarily confirmed electrical faults.

## Dataset

**UCI Individual Household Electric Power Consumption Dataset**

Source: https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption

The dataset contains household electricity measurements collected over several years.

## Project Structure

```text
smart-energy-monitor/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_anomaly_detection.ipynb
│
├── results/
├── src/
├── requirements.txt
└── README.md
```

## Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/devikaprasoondp7-jpg/smart-energy-monitor.git
```

2. Navigate to the project directory:

```bash
cd smart-energy-monitor
```

3. Create a virtual environment:

```bash
python -m venv venv
```

4. Activate the environment on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

5. Install dependencies:

```bash
pip install -r requirements.txt
```

6. Download the UCI dataset and complete the preprocessing and model-training notebooks to generate the required local data and model files.

7. Run the Streamlit application:

```bash
streamlit run app/streamlit_app.py
```

## Future Improvements

- Multi-hour electricity consumption forecasting.
- Improved anomaly analysis.
- More interactive dashboard visualizations.
- Real-time electricity monitoring.
- Energy-saving recommendations.

## Author

Developed as a Machine Learning project using Python and Streamlit.