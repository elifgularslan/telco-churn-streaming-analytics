import json
import time
import pandas as pd
from kafka import KafkaProducer

# Step 1 · Configure Kafka broker and topic
KAFKA_BROKER = "localhost:9092"
TOPIC_NAME = "telco-churn"

# Create Kafka producer that serializes each row as a UTF-8 JSON message
producer = KafkaProducer(
    bootstrap_servers=[KAFKA_BROKER],
    value_serializer=lambda v: json.dumps(v).encode("utf-8")
)

# Step 2 · Read unseen streaming split (704 customer records)
stream_df = pd.read_csv("dataset/stream_data.csv")
print(f"Kafka Producer started | Records to stream: {len(stream_df)}")
print(f"Target topic: '{TOPIC_NAME}' | Rate: 1 message/second\n")

try:
    # Step 3 · Stream rows one by one to Apache Kafka
    for idx, row in stream_df.iterrows():
        record = row.to_dict()
        producer.send(TOPIC_NAME, value=record)
        producer.flush()

        print(
            f"[{idx + 1}/{len(stream_df)}] Sent -> "
            f"customerID: {record['customerID']} | "
            f"Contract: {record['Contract']} | "
            f"MonthlyCharges: ${record['MonthlyCharges']:.2f}"
        )
        time.sleep(1.0)

except KeyboardInterrupt:
    print("\nProducer stopped by user.")
finally:
    producer.close()
    print("Kafka connection closed.")