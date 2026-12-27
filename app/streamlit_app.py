
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
from pathlib import Path
# Dashboard configuration
st.set_page_config(
    page_title="Smart Energy Monitor",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)
# Custom styling
st.markdown("""
<style>
    .main {
        background-color: #f5f7fb;
    }

    h1 {
        color: #172554;
        font-weight: 700;
    }

    h2, h3 {
        color: #1e3a5f;
    }

    [data-testid="stMetric"] {
        background-color: white;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 2px 6px rgba(0,0,0,0.04);
    }

    [data-testid="stSidebar"] {
        background-color: #eaf0fa;
    }
</style>
""", unsafe_allow_html=True)
# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Load trained models
forecast_model = joblib.load(
    BASE_DIR / "models" / "xgboost_energy_model.pkl"
)

anomaly_model = joblib.load(
    BASE_DIR / "models" / "isolation_forest_model.pkl"
)

# Load processed data
data = pd.read_csv(
    BASE_DIR / "data" / "processed" / "hourly_electricity_cleaned.csv",
    index_col=0,
    parse_dates=True
)

anomaly_data = pd.read_csv(
    BASE_DIR / "data" / "processed" / "electricity_anomaly_results.csv",
    index_col=0,
    parse_dates=True
)

st.set_page_config(
    page_title="Smart Energy Monitor",
    page_icon="⚡",
    layout="wide"
)
# Sidebar


st.sidebar.write(
    "Machine Learning Based Household Energy Analysis"
)

st.sidebar.divider()

st.sidebar.subheader("Project Information")

st.sidebar.write("* Electricity Forecasting")
st.sidebar.write("* Anomaly Detection")
st.sidebar.write("* XGBoost + Isolation Forest")

st.sidebar.divider()

st.sidebar.caption("Developed using Python and Streamlit")
# Dashboard title
st.title(" Smart Energy Monitor")

st.markdown(
    "### Household Electricity Forecasting & Anomaly Detection"
)
st.markdown("""
This application uses Machine Learning to analyze household
electricity consumption, forecast future energy usage, and
identify unusual consumption patterns.

**Dataset:** UCI Individual Household Electric Power Consumption

**Models used:** XGBoost Regressor and Isolation Forest
""")

st.caption(
    f"Dataset period: {data.index.min().date()} "
    f"to {data.index.max().date()}"
)

st.write(
    "Monitor electricity consumption, forecast energy usage, "
    "and identify unusual consumption patterns using Machine Learning."
)

st.divider()

# Key metrics
col1, col2, col3 = st.columns(3)

average_consumption = data["Global_active_power"].mean()
maximum_consumption = data["Global_active_power"].max()
total_anomalies = (
    anomaly_data["Anomaly"] == "Anomaly"
).sum()

col1.metric(
    "Average Consumption",
    f"{average_consumption:.2f} kW"
)

col2.metric(
    "Maximum Consumption",
    f"{maximum_consumption:.2f} kW"
)

col3.metric(
    "Anomalies Detected",
    f"{total_anomalies:,}"
)

st.divider()
st.header(" Electricity Consumption Trends")

# Date filter
# Use dates with valid electricity consumption readings
valid_data = data.dropna(subset=["Global_active_power"])

min_date = valid_data.index.min().date()
max_date = valid_data.index.max().date()

start_date = st.date_input(
    "Select starting date",
    value=min_date,
    min_value=min_date,
    max_value=max_date
)

end_date = st.date_input(
    "Select ending date",
    value=max_date,
    min_value=min_date,
    max_value=max_date
)

filtered_data = data.loc[
    (data.index.date >= start_date) &
    (data.index.date <= end_date)
]

if not filtered_data.empty:
    fig, ax = plt.subplots(figsize=(14, 5))

    ax.plot(
        filtered_data.index,
        filtered_data["Global_active_power"],
        linewidth=0.8
    )

    ax.set_title("Hourly Electricity Consumption")
    ax.set_xlabel("Date")
    ax.set_ylabel("Active Power (kW)")
    ax.grid(True, alpha=0.3)

    st.pyplot(fig)
else:
    st.warning("No data available for the selected date range.")
st.divider()

st.header(" Anomaly Detection")

st.write(
    "The Isolation Forest model identifies unusual "
    "electricity consumption patterns."
)

# Filter anomalies using selected date range
filtered_anomalies = anomaly_data.loc[
    (anomaly_data.index.date >= start_date) &
    (anomaly_data.index.date <= end_date)
]

anomaly_points = filtered_anomalies[
    filtered_anomalies["Anomaly"] == "Anomaly"
]

col1, col2 = st.columns(2)

col1.metric(
    "Anomalies in Selected Period",
    f"{len(anomaly_points):,}"
)

col2.metric(
    "Normal Readings",
    f"{(filtered_anomalies['Anomaly'] == 'Normal').sum():,}"
)

# Plot normal consumption and anomalies
fig, ax = plt.subplots(figsize=(14, 5))

normal_points = filtered_anomalies[
    filtered_anomalies["Anomaly"] == "Normal"
]

ax.plot(
    normal_points.index,
    normal_points["Global_active_power"],
    label="Normal",
    alpha=0.5,
    linewidth=0.7
)

ax.scatter(
    anomaly_points.index,
    anomaly_points["Global_active_power"],
    color="red",
    label="Anomaly",
    s=15
)

ax.set_title("Detected Electricity Consumption Anomalies")
ax.set_xlabel("Date")
ax.set_ylabel("Active Power (kW)")
ax.legend()
ax.grid(True, alpha=0.3)

st.pyplot(fig)

# Display anomaly records
st.subheader("Unusual Consumption Records")

if not anomaly_points.empty:
    st.dataframe(
        anomaly_points.sort_values("Anomaly_Score").head(20),
        use_container_width=True
    )
else:
    st.info("No anomalies detected in this date range.")
st.divider()

st.header(" Electricity Consumption Forecasting")

st.write(
    "Use the trained XGBoost model to predict electricity "
    "consumption for the next hour."
)

# Get the latest available readings
latest = data.dropna().iloc[-1]

# Prepare next-hour features
next_time = latest.name + pd.Timedelta(hours=1)

power = data["Global_active_power"]

forecast_features = pd.DataFrame([{
    "hour": next_time.hour,
    "day": next_time.day,
    "day_of_week": next_time.dayofweek,
    "month": next_time.month,
    "is_weekend": int(next_time.dayofweek >= 5),
    "lag_1": power.iloc[-1],
    "lag_2": power.iloc[-2],
    "lag_3": power.iloc[-3],
    "lag_24": power.iloc[-24],
    "lag_48": power.iloc[-48],
    "lag_168": power.iloc[-168],
    "rolling_mean_3": power.iloc[-3:].mean(),
    "rolling_mean_24": power.iloc[-24:].mean(),
    "rolling_mean_168": power.iloc[-168:].mean()
}])

# Generate prediction
predicted_consumption = forecast_model.predict(
    forecast_features
)[0]

col1, col2 = st.columns(2)

col1.metric(
    "Latest Recorded Consumption",
    f"{latest['Global_active_power']:.2f} kW"
)

col2.metric(
    "Next-Hour Predicted Consumption",
    f"{predicted_consumption:.2f} kW"
)

st.caption(
    "This prediction uses the latest available historical reading "
    "and its lag and rolling features."
)
st.divider()

st.header(" Actual vs Predicted Consumption")

# Load ML dataset
ml_data = pd.read_csv(
    BASE_DIR / "data" / "processed" / "electricity_ml_dataset.csv",
    index_col=0,
    parse_dates=True
)

feature_columns = [
    "hour", "day", "day_of_week", "month", "is_weekend",
    "lag_1", "lag_2", "lag_3", "lag_24", "lag_48", "lag_168",
    "rolling_mean_3", "rolling_mean_24", "rolling_mean_168"
]

split_index = int(len(ml_data) * 0.8)
test_data = ml_data.iloc[split_index:]

X_test = test_data[feature_columns]
y_test = test_data["Global_active_power"]

# Generate predictions
historical_predictions = forecast_model.predict(X_test)

# Display first 200 test observations
fig, ax = plt.subplots(figsize=(14, 5))

ax.plot(
    y_test.index[:200],
    y_test.iloc[:200],
    label="Actual Consumption",
    linewidth=1
)

ax.plot(
    y_test.index[:200],
    historical_predictions[:200],
    label="Predicted Consumption",
    linewidth=1
)

ax.set_title("Actual vs Predicted Electricity Consumption")
ax.set_xlabel("Date")
ax.set_ylabel("Active Power (kW)")
ax.legend()
ax.grid(True, alpha=0.3)

st.pyplot(fig)
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
st.divider()

st.header(" Forecasting Model Performance")

mae = mean_absolute_error(y_test, historical_predictions)
rmse = np.sqrt(mean_squared_error(y_test, historical_predictions))
r2 = r2_score(y_test, historical_predictions)

col1, col2, col3 = st.columns(3)

col1.metric("MAE", f"{mae:.4f} kW")
col2.metric("RMSE", f"{rmse:.4f} kW")
col3.metric("R² Score", f"{r2:.4f}")

st.caption(
    "Evaluation metrics are calculated on the chronological test dataset."
)