import os
import sys

# Configure Java 17, Hadoop (winutils), and Python paths for PySpark on Windows
jdk17_path = r"C:\Program Files\Microsoft\jdk-17.0.21.103-hotspot"
if os.path.exists(jdk17_path):
    os.environ["JAVA_HOME"] = jdk17_path
    os.environ["PATH"] = os.path.join(jdk17_path, "bin") + ";" + os.environ.get("PATH", "")

if os.name == "nt" and os.path.exists(r"C:\hadoop"):
    os.environ["HADOOP_HOME"] = r"C:\hadoop"
    os.environ["PATH"] = r"C:\hadoop\bin;" + os.environ.get("PATH", "")

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

import pandas as pd
import pyspark
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array

# Automatically match the official Spark-Kafka connector to the installed PySpark version
spark_ver = pyspark.__version__
scala_ver = "2.13" if int(spark_ver.split(".")[0]) >= 4 else "2.12"
kafka_package = f"org.apache.spark:spark-sql-kafka-0-10_{scala_ver}:{spark_ver}"

# Step 1 · Start Spark Structured Streaming session (Spark Web UI -> localhost:4040)
spark = (
    SparkSession.builder
    .appName("TelcoChurnStreamingAnalytics")
    .master("local[*]")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.jars.packages", kafka_package)
    .config("spark.sql.ansi.enabled", "false")
    .config("spark.sql.shuffle.partitions", "3")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

# Load the fitted offline Spark MLlib PipelineModel
os.makedirs("out/preds", exist_ok=True)
model = PipelineModel.load("model/churn_pipeline_model")
print("Loaded fitted Spark MLlib PipelineModel successfully.")
print("Spark Web UI running at: http://localhost:4040\n")

# Step 2 · Define JSON schema for incoming customer records
schema = StructType([
    StructField("customerID", StringType(), True),
    StructField("gender", StringType(), True),
    StructField("SeniorCitizen", StringType(), True),
    StructField("Partner", StringType(), True),
    StructField("Dependents", StringType(), True),
    StructField("tenure", StringType(), True),
    StructField("PhoneService", StringType(), True),
    StructField("MultipleLines", StringType(), True),
    StructField("InternetService", StringType(), True),
    StructField("OnlineSecurity", StringType(), True),
    StructField("OnlineBackup", StringType(), True),
    StructField("DeviceProtection", StringType(), True),
    StructField("TechSupport", StringType(), True),
    StructField("StreamingTV", StringType(), True),
    StructField("StreamingMovies", StringType(), True),
    StructField("Contract", StringType(), True),
    StructField("PaperlessBilling", StringType(), True),
    StructField("PaymentMethod", StringType(), True),
    StructField("MonthlyCharges", StringType(), True),
    StructField("TotalCharges", StringType(), True),
    StructField("Churn", StringType(), True),
])

# Step 3 · Read live stream from Apache Kafka topic 'telco-churn'
raw_stream = (
    spark.readStream
    .format("kafka")
    .option("kafka.bootstrap.servers", "localhost:9092")
    .option("subscribe", "telco-churn")
    .option("startingOffsets", "earliest")
    .load()
)

# Parse JSON payload into columns and keep Kafka arrival timestamp as event_time
parsed_stream = (
    raw_stream
    .select(
        F.col("timestamp").alias("event_time"),
        F.from_json(F.col("value").cast("string"), schema).alias("data")
    )
    .select("event_time", "data.*")
)

# Step 4 · Apply identical type conversions used during offline training
clean_stream = (
    parsed_stream
    .withColumn("SeniorCitizen", F.col("SeniorCitizen").cast("double"))
    .withColumn("tenure", F.col("tenure").cast("double"))
    .withColumn("MonthlyCharges", F.col("MonthlyCharges").cast("double"))
    .withColumn(
        "TotalCharges",
        F.when(F.trim(F.col("TotalCharges")) == "", F.lit(None))
         .otherwise(F.trim(F.col("TotalCharges")))
         .cast("double")
    )
)

# Step 5 · Transform streaming micro-batches with the fitted MLlib PipelineModel
predictions = model.transform(clean_stream)

# Extract positive-class churn probability (index 1 of probability vector)
final_stream = predictions.select(
    "event_time",
    "customerID",
    F.col("tenure").cast("int").alias("tenure"),
    F.col("Contract").alias("contract"),
    "InternetService",
    "MonthlyCharges",
    F.round(vector_to_array(F.col("probability"))[1], 4).alias("probability"),
    "prediction"
)

# Step 6 · Print micro-batch predictions to console and write Parquet files for Streamlit
def process_micro_batch(batch_df, batch_id):
    rows = [r.asDict() for r in batch_df.collect()]
    row_count = len(rows)
    if row_count == 0:
        return

    print("-" * 55)
    print(f"Batch: {batch_id}   ({row_count} records)")
    print("-" * 55)
    batch_df.select(
        "customerID", "tenure", "contract", "probability", "prediction"
    ).show(10, truncate=False)

    # Atomically write micro-batch Parquet file so Streamlit never reads a partial file
    pdf = pd.DataFrame(rows)
    tmp_file = f"out/preds/.batch_{batch_id:05d}.parquet.tmp"
    final_file = f"out/preds/batch_{batch_id:05d}.parquet"
    pdf.to_parquet(tmp_file, index=False)
    os.replace(tmp_file, final_file)

query = (
    final_stream.writeStream
    .foreachBatch(process_micro_batch)
    .trigger(processingTime="5 seconds")
    .option("checkpointLocation", "out/checkpoints")
    .start()
)

query.awaitTermination()