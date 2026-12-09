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

import numpy as np
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    Imputer,
    StringIndexer,
    OneHotEncoder,
    VectorAssembler,
    StandardScaler,
)
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)

# Step 1 · Load raw CSV data and run a data-quality check
raw_pdf = pd.read_csv("dataset/Telco-Customer-Churn.csv")
print(f"Total dataset shape: {raw_pdf.shape[0]} rows, {raw_pdf.shape[1]} columns")

# Data-quality check: count whitespace-only (" ") entries in TotalCharges
blank_mask = raw_pdf["TotalCharges"].astype(str).str.strip() == ""
print(f"Data-quality check -> blank rows in TotalCharges: {np.sum(blank_mask)}")

# Split dataset: keep 90% as history for offline training/testing, stream the remaining 10%
shuffled_pdf = raw_pdf.sample(frac=1.0, random_state=42).reset_index(drop=True)
stream_size = int(len(shuffled_pdf) * 0.10)

stream_pdf = shuffled_pdf.iloc[:stream_size]
offline_pdf = shuffled_pdf.iloc[stream_size:]

stream_pdf.to_csv("dataset/stream_data.csv", index=False)
offline_pdf.to_csv("dataset/offline_train_eval.csv", index=False)
print(f"Reserved for live Kafka stream : {len(stream_pdf)} rows")
print(f"Reserved for offline train/test: {len(offline_pdf)} rows")

# Step 2 · Start local Spark session
spark = (
    SparkSession.builder
    .appName("TelcoChurnOfflineTraining")
    .master("local[*]")
    .config("spark.driver.host", "127.0.0.1")
    .config("spark.driver.bindAddress", "127.0.0.1")
    .config("spark.sql.ansi.enabled", "false")
    .getOrCreate()
)
spark.sparkContext.setLogLevel("WARN")

# Load offline dataset into a Spark DataFrame
df = spark.read.csv("dataset/offline_train_eval.csv", header=True, inferSchema=False)

# Step 3 · Cast numeric columns to double and create binary target column (label)
clean_df = (
    df.withColumn("SeniorCitizen", F.col("SeniorCitizen").cast("double"))
      .withColumn("tenure", F.col("tenure").cast("double"))
      .withColumn("MonthlyCharges", F.col("MonthlyCharges").cast("double"))
      .withColumn(
          "TotalCharges",
          F.when(F.trim(F.col("TotalCharges")) == "", F.lit(None))
           .otherwise(F.trim(F.col("TotalCharges")))
           .cast("double")
      )
      .withColumn("label", F.when(F.col("Churn") == "Yes", 1.0).otherwise(0.0))
)

# Step 4 · Split offline history into training (~78%) and held-out test (~22%) sets
train_df, test_df = clean_df.randomSplit([0.7778, 0.2222], seed=42)
train_count = train_df.count()
test_count = test_df.count()
print(f"Training set: {train_count} rows | Test set: {test_count} rows")

# Step 5 · Build the Spark MLlib Pipeline (identical pipeline will run on the stream)
categorical_cols = [
    "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
    "PaperlessBilling", "PaymentMethod"
]
numeric_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
imputed_cols = [f"{c}_imp" for c in numeric_cols]
indexed_cols = [f"{c}_idx" for c in categorical_cols]
encoded_cols = [f"{c}_ohe" for c in categorical_cols]

# Handle missing values, encode categories, assemble features, and scale
imputer = Imputer(inputCols=numeric_cols, outputCols=imputed_cols, strategy="median")
indexer = StringIndexer(inputCols=categorical_cols, outputCols=indexed_cols, handleInvalid="keep")
encoder = OneHotEncoder(inputCols=indexed_cols, outputCols=encoded_cols)
assembler = VectorAssembler(
    inputCols=encoded_cols + ["SeniorCitizen"] + imputed_cols,
    outputCol="raw_features",
    handleInvalid="keep"
)
scaler = StandardScaler(inputCol="raw_features", outputCol="features", withStd=True, withMean=False)
lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=50)

pipeline = Pipeline(stages=[imputer, indexer, encoder, assembler, scaler, lr])
print("\nTraining Spark MLlib Pipeline model...")
model = pipeline.fit(train_df)

# Step 6 · Evaluate model on the held-out test set
predictions = model.transform(test_df)

auc_eval = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderROC")
acc_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="accuracy")
f1_eval = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction", metricName="f1")

auc = auc_eval.evaluate(predictions)
accuracy = acc_eval.evaluate(predictions)
f1_weighted = f1_eval.evaluate(predictions)

tp = predictions.filter((F.col("label") == 1.0) & (F.col("prediction") == 1.0)).count()
fp = predictions.filter((F.col("label") == 0.0) & (F.col("prediction") == 1.0)).count()
fn = predictions.filter((F.col("label") == 1.0) & (F.col("prediction") == 0.0)).count()
precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
f1_binary = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

print("\n" + "=" * 55)
print(f"HELD-OUT TEST SET EVALUATION ({test_count} rows)")
print("=" * 55)
print(f"AUC-ROC            : {auc:.4f}")
print(f"Accuracy           : {accuracy:.4f}")
print(f"F1 Score (Weighted): {f1_weighted:.4f}")
print(f"F1 Score (Churn=1) : {f1_binary:.4f}")
print("=" * 55 + "\n")

# Step 7 · Save fitted pipeline model for Spark Structured Streaming
model_path = "model/churn_pipeline_model"
model.write().overwrite().save(model_path)
print(f"Saved fitted pipeline model -> {model_path}")

spark.stop()