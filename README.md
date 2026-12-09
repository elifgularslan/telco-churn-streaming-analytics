# Real-Time Telco Customer Churn Streaming Analytics

End-to-end streaming data analytics system built with **Apache Kafka (KRaft)**, **Apache Spark Structured Streaming**, **Spark MLlib**, **Parquet**, and **Streamlit**.

## System Architecture
`Telco Churn CSV` → `Kafka Producer (1 msg/s)` → `Apache Kafka (KRaft, 3 partitions)` → `Spark Structured Streaming + MLlib Pipeline` → `Parquet Store` → `Live Streamlit Dashboard (5s refresh)`

## Model Performance (Held-Out Test Set: 1,348 Rows)
- **Algorithm:** Spark MLlib Pipeline (`Imputer` → `StringIndexer` → `OneHotEncoder` → `VectorAssembler` → `StandardScaler` → `LogisticRegression`)
- **AUC-ROC:** `0.8441`
- **Accuracy:** `0.7960`
- **F1 Score (Weighted):** `0.7891`
- **F1 Score (Churn=1):** `0.5776`

## Project Structure
```text
TelcoChurnStreaming/
├── dataset/
│   └── Telco-Customer-Churn.csv   # IBM Telco Customer Churn dataset (7,043 rows, 21 columns)
├── model/
│   └── churn_pipeline_model/      # Saved Spark MLlib PipelineModel
├── docker-compose.yml             # Apache Kafka 3.9 in KRaft mode (no ZooKeeper)
├── train_model.py                 # Offline data split, MLlib pipeline training & evaluation
├── producer.py                    # Streams unseen customer records as JSON to Kafka (1 msg/s)
├── spark_consumer.py              # Spark Structured Streaming consumer + MLlib inference -> Parquet
├── dashboard.py                   # Live Streamlit monitoring dashboard (5s auto-refresh)
└── requirements.txt               # Python dependencies
```

## How to Run
1. **Start Apache Kafka (KRaft mode):**
   ```bash
   docker compose up -d
   ```
2. **Train offline MLlib model & split streaming dataset:**
   ```bash
   python train_model.py
   ```
3. **Start Spark Structured Streaming consumer:**
   ```bash
   python spark_consumer.py
   ```
4. **Start Kafka JSON producer (in a new terminal):**
   ```bash
   python producer.py
   ```
5. **Launch live Streamlit dashboard (in a new terminal):**
   ```bash
   streamlit run dashboard.py
   ```

- **Live Dashboard:** `http://localhost:8501`
- **Spark Web UI:** `http://localhost:4040`