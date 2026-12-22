"""
Module de Spark Structured Streaming : ingestion simulée des données de pluie.
Simule un flux en temps réel en envoyant les données CSV ligne par ligne dans un répertoire.
"""
import os
import time
import shutil
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, FloatType, IntegerType, DateType

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')
STREAM_INPUT_DIR = os.path.join(BASE_DIR, 'data', 'stream_input')
STREAM_CHECKPOINT_DIR = os.path.join(BASE_DIR, 'data', 'stream_checkpoint')
STREAM_OUTPUT_DIR = os.path.join(BASE_DIR, 'data', 'stream_output')


def get_pluie_schema():
    return StructType([
        StructField("date", StringType(), True),
        StructField("station", StringType(), True),
        StructField("pluie_mm", FloatType(), True),
        StructField("annee_hydrologique", StringType(), True),
        StructField("mois", IntegerType(), True),
        StructField("jour", IntegerType(), True),
    ])


def simulate_stream(batch_size=50, delay=0.5):
    """Simule un flux en déposant des mini-fichiers CSV dans le répertoire d'entrée."""
    for d in [STREAM_INPUT_DIR, STREAM_CHECKPOINT_DIR, STREAM_OUTPUT_DIR]:
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)

    df = pd.read_csv(os.path.join(PROCESSED_DIR, 'pluie_tachfine.csv'))
    total = len(df)
    batch_num = 0

    print(f"Simulation du flux : {total} enregistrements, batch_size={batch_size}")
    for start in range(0, total, batch_size):
        batch = df.iloc[start:start + batch_size]
        batch_file = os.path.join(STREAM_INPUT_DIR, f'batch_{batch_num:04d}.csv')
        batch.to_csv(batch_file, index=False)
        batch_num += 1
        if delay > 0:
            time.sleep(delay)

    print(f"Flux simulé : {batch_num} batches déposés dans {STREAM_INPUT_DIR}")
    return batch_num


def run_structured_streaming(spark, duration_seconds=30):
    """Lance le Structured Streaming pour consommer les fichiers CSV déposés."""
    for d in [STREAM_INPUT_DIR, STREAM_CHECKPOINT_DIR, STREAM_OUTPUT_DIR]:
        os.makedirs(d, exist_ok=True)

    schema = get_pluie_schema()

    stream_df = (
        spark.readStream
        .option("header", "true")
        .schema(schema)
        .csv(STREAM_INPUT_DIR)
    )

    agg_df = (
        stream_df
        .groupBy("annee_hydrologique", "mois")
        .agg(
            {"pluie_mm": "sum", "*": "count"}
        )
        .withColumnRenamed("sum(pluie_mm)", "pluie_totale_mm")
        .withColumnRenamed("count(1)", "nb_jours")
    )

    query = (
        agg_df.writeStream
        .outputMode("complete")
        .format("csv")
        .option("path", STREAM_OUTPUT_DIR)
        .option("checkpointLocation", STREAM_CHECKPOINT_DIR)
        .option("header", "true")
        .trigger(processingTime="5 seconds")
        .start()
    )

    print(f"Streaming démarré, attente de {duration_seconds}s...")
    query.awaitTermination(timeout=duration_seconds)
    query.stop()
    print("Streaming terminé.")

    result_df = spark.read.option("header", "true").csv(STREAM_OUTPUT_DIR)
    print(f"Résultats du streaming : {result_df.count()} agrégations")
    return result_df


if __name__ == '__main__':
    import threading

    spark = (
        SparkSession.builder
        .appName("PluieStreaming")
        .master("local[*]")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    producer = threading.Thread(target=simulate_stream, kwargs={"batch_size": 100, "delay": 0.3})
    producer.start()

    time.sleep(2)
    result = run_structured_streaming(spark, duration_seconds=60)
    result.show(20)
    producer.join()
    spark.stop()
