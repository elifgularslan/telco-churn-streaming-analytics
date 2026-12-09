import os
import glob
import pandas as pd
import streamlit as st

# Configure wide page layout
st.set_page_config(page_title="Telco Churn Live Monitor", layout="wide")

st.title("Customer Churn Real-Time Streaming Monitor")
st.caption("Apache Kafka (KRaft)  →  Spark Structured Streaming + MLlib  →  Parquet  →  Streamlit (5s auto-refresh)")


# Step 1 · Auto-refreshing live dashboard panel (runs every 5 seconds)
@st.fragment(run_every="5s")
def live_panel():
    parquet_files = sorted(glob.glob(os.path.join("out", "preds", "*.parquet")))

    if not parquet_files:
        st.info("Waiting for first micro-batch from Spark Structured Streaming...")
        return

    # Read and combine all micro-batch Parquet files
    df = pd.concat([pd.read_parquet(f) for f in parquet_files], ignore_index=True)
    df["event_time"] = pd.to_datetime(df["event_time"])
    df = df.sort_values("event_time")

    total_events = len(df)
    churn_alerts = int((df["prediction"] == 1.0).sum())
    churn_rate = df["prediction"].mean()
    avg_prob = df["probability"].mean()

    # Step 2 · Top KPI metric panels
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Processed Events", f"{total_events}")
    c2.metric("Churn Alerts", f"{churn_alerts}")
    c3.metric("Live Churn Rate", f"{churn_rate:.1%}")
    c4.metric("Avg Churn Probability", f"{avg_prob:.2f}")

    st.divider()

    # Step 3 · Time-series chart and contract breakdown chart
    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("Events and Churn Alerts Over Time (10s Windows)")
        ts = (
            df.set_index("event_time")
              .resample("10s")["prediction"]
              .agg(Events="count", Churn_Alerts="sum")
        )
        st.line_chart(ts)

    with right_col:
        st.subheader("Customers vs. Churn Alerts by Contract Type")
        by_contract = (
            df.groupby("contract")["prediction"]
              .agg(Total_Customers="count", Churn_Alerts="sum")
        )
        st.bar_chart(by_contract)

    # Step 4 · Table of latest flagged high-risk customers
    st.subheader("Latest High-Risk Churn Alerts (prediction = 1.0)")
    alerts_df = (
        df[df["prediction"] == 1.0]
        .sort_values("event_time", ascending=False)
        .head(15)[
            [
                "event_time",
                "customerID",
                "tenure",
                "contract",
                "InternetService",
                "MonthlyCharges",
                "probability",
                "prediction",
            ]
        ]
    )
    st.dataframe(alerts_df, hide_index=True)


live_panel()