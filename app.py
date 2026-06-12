import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import plotly.express as px
import plotly.graph_objects as go

# ==================================================
# PAGE CONFIG
# ==================================================

st.set_page_config(
    page_title="Air Passenger Forecasting",
    page_icon="✈️",
    layout="wide"
)

# ==================================================
# LOAD FILES
# ==================================================

model = tf.keras.models.load_model(
    "models/lstm_model.keras"
)

scaler = joblib.load(
    "models/scaler.pkl"
)

lookback = joblib.load(
    "models/lookback.pkl"
)

df = pd.read_csv(
    "data/airline-passengers.csv"
)

# ==================================================
# IDENTIFY COLUMNS
# ==================================================

date_col = df.columns[0]
passenger_col = df.columns[-1]

# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.title("ℹ️ Model Information")

    st.markdown("---")

    st.write("**Model:** LSTM")

    st.write("**Lookback Window:**")
    st.write(f"{lookback} Months")

    st.write("**Architecture:**")

    st.code("""
LSTM(64)
↓
Dropout(0.2)
↓
LSTM(32)
↓
Dropout(0.2)
↓
Dense(1)
""")

# ==================================================
# TITLE
# ==================================================

st.title("✈️ Air Passenger Forecasting using LSTM")

st.markdown(
    "Forecast future airline passenger counts using a Long Short-Term Memory (LSTM) neural network."
)

st.markdown("---")

# ==================================================
# DATA OVERVIEW
# ==================================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Total Records",
        len(df)
    )

with col2:
    st.metric(
        "Minimum Passengers",
        int(df[passenger_col].min())
    )

with col3:
    st.metric(
        "Maximum Passengers",
        int(df[passenger_col].max())
    )

# ==================================================
# HISTORICAL TREND
# ==================================================

st.subheader("📈 Historical Passenger Trend")

fig = px.line(
    df,
    x=date_col,
    y=passenger_col
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ==================================================
# NEXT MONTH FORECAST
# ==================================================

scaled_data = scaler.transform(
    df[[passenger_col]]
)

last_sequence = scaled_data[-lookback:]

last_sequence = last_sequence.reshape(
    1,
    lookback,
    1
)

prediction = model.predict(
    last_sequence,
    verbose=0
)

next_month = scaler.inverse_transform(
    prediction
)

forecast_value = int(
    next_month[0][0]
)

st.markdown("---")

st.subheader("🔮 Forecast Result")

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "Predicted Next Month Passengers",
        forecast_value
    )

with col2:

    current_value = int(
        df[passenger_col].iloc[-1]
    )

    change = (
        (
            forecast_value -
            current_value
        )
        /
        current_value
    ) * 100

    st.metric(
        "Expected Change",
        f"{change:.2f}%"
    )

# ==================================================
# GAUGE CHART
# ==================================================

st.subheader("📊 Forecast Gauge")

fig = go.Figure(
    go.Indicator(
        mode="gauge+number",
        value=forecast_value,
        title={
            "text":
            "Predicted Passengers"
        },
        gauge={
            "axis": {
                "range": [
                    0,
                    int(df[passenger_col].max() * 1.2)
                ]
            }
        }
    )
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ==================================================
# FUTURE FORECAST
# ==================================================

st.subheader("🚀 Future 12-Month Forecast")

future_values = []

sequence = scaled_data[-lookback:].copy()

for _ in range(12):

    pred = model.predict(
        sequence.reshape(
            1,
            lookback,
            1
        ),
        verbose=0
    )

    value = scaler.inverse_transform(
        pred
    )[0][0]

    future_values.append(value)

    sequence = np.append(
        sequence[1:],
        pred
    )

future_df = pd.DataFrame(
    {
        "Month": list(
            range(
                1,
                13
            )
        ),
        "Forecast": future_values
    }
)

fig = px.line(
    future_df,
    x="Month",
    y="Forecast",
    markers=True
)

st.plotly_chart(
    fig,
    use_container_width=True
)

# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

st.success(
    f"Next Month Forecast: {forecast_value} passengers"
)