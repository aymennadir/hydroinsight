# Databricks notebook source
# MAGIC %md
# MAGIC # Pipeline Big Data : Analyse des Précipitations et Barrages
# MAGIC
# MAGIC **Module :** Processus décisionnel Big Data
# MAGIC **Technologies :** Apache Spark, Spark SQL, Spark MLlib, Structured Streaming
# MAGIC **Source :** [data.gov.ma](https://data.gov.ma) — Portail national des données ouvertes du Maroc
# MAGIC
# MAGIC ## Datasets
# MAGIC 1. **Pluie journalière du barrage Y.B. TACHFINE (2000-2024)** — [Lien](https://data.gov.ma/data/fr/dataset/pluie-journaliere-du-barrage-y-b-tachfine-1967-2024)
# MAGIC 2. **Situation journalière des barrages du bassin du Tensift (2026)** — [Lien](https://data.gov.ma/data/fr/dataset/situation-journaliere-des-barrages-dans-le-bassin-du-tensift)

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Configuration et collecte des données

# COMMAND ----------

# MAGIC %pip install openpyxl requests

# COMMAND ----------

import os
import re
import requests
import pandas as pd
from io import BytesIO

# Repertoire local /tmp (fonctionne sur tous les workspaces Databricks)
LOCAL_DIR = "/tmp/projet_pluie_barrages"
os.makedirs(f"{LOCAL_DIR}/raw", exist_ok=True)
os.makedirs(f"{LOCAL_DIR}/processed", exist_ok=True)

# Spark lira les fichiers via file:/tmp/...
SPARK_DIR = f"file:{LOCAL_DIR}/processed"

print(f"Repertoire de travail : {LOCAL_DIR}")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Téléchargement des données depuis data.gov.ma

# COMMAND ----------

# IDs des ressources sur data.gov.ma pour la pluie Tachfine
PLUIE_DATASET_ID = "16a867e2-1b7f-4cd8-9322-24a11cbf7ddb"
PLUIE_RESOURCES = {
    2000: "65da73da-f94e-4c2f-81c1-42c4ae6b3b05",
    2001: "13966c73-4bcf-4c81-b66c-b1857370b6ee",
    2002: "56e4752e-15e9-4b07-a30b-67bcf2226fba",
    2003: "36452410-26e3-4676-b1b9-49b69ca7dc98",
    2004: "629146e0-68fc-4962-bcf8-6e2ed0ade5a3",
    2005: "0db6033d-5bab-4a4a-b787-2e10b53ba199",
    2006: "72b287cc-ad4f-4613-98ac-e5d03a63455d",
    2007: "c2171b45-c7e3-4263-9742-cf3bdca6df7c",
    2008: "74c61de6-1c66-4d9c-8de3-4a2d6eb17a66",
    2009: "1868fea4-208c-40c8-b629-7d5f57a518b3",
    2010: "362df96d-2571-4e62-b1b0-8416202fcec6",
    2011: "961586a6-d5bc-46fd-87bd-5cb069eb1eb8",
    2012: "63d60700-766b-4f8d-9b44-7ddf5a6a6117",
    2013: "912a50f7-34f0-4ecf-b092-46e7fca63940",
    2014: "7e7f9bde-1695-474e-bd88-02d8694a33b7",
    2015: "b2824941-aea3-4094-9090-cff279e8642f",
    2016: "d532d340-b5dd-4337-8e31-326403dcef10",
    "2020-2021": "953a36b5-9bb6-4d24-83aa-8d2ca222e97e",
    "2021-2022": "03523637-d27c-4176-bfa6-e2df23ca6bea",
    "2022-2023": "b61df989-e461-4f49-b323-de357d65e948",
    "2023-2024": "43719a76-aa91-492a-9f1e-4ca554280df6",
}

BARRAGE_DATASET_ID = "0aff0dd1-3c7e-4e14-9cbf-18782902a6e4"
BARRAGE_RESOURCES = {
    "aout_2026": "0b69e96f-6c95-40ff-8c91-3721984b2613",
    "sept_2026": "57580e59-8b9c-4bde-bf9f-2a25107bbf6e",
    "oct_2026": "aae7d44c-6170-45cf-a21a-9a6fde498c3a",
}

def download_resource(dataset_id, resource_id, filename):
    """Telecharge un fichier depuis data.gov.ma vers /tmp local."""
    url = f"https://data.gov.ma/data/fr/dataset/{dataset_id}/resource/{resource_id}/download/{filename}"
    filepath = f"{LOCAL_DIR}/raw/{filename}"
    if os.path.exists(filepath):
        return filepath
    try:
        resp = requests.get(url, timeout=30)
        resp.raise_for_status()
        with open(filepath, 'wb') as f:
            f.write(resp.content)
        return filepath
    except Exception as e:
        print(f"  Erreur {filename}: {e}")
        return None

# Telechargement pluie
print("Telechargement des donnees de pluie...")
pluie_files = []
for year, rid in PLUIE_RESOURCES.items():
    fname = f"pluie_tachfine_{year}.xlsx"
    path = download_resource(PLUIE_DATASET_ID, rid, fname)
    if path:
        pluie_files.append((year, path))
        print(f"  OK {fname}")

# Telechargement barrages
print("\nTelechargement des donnees de barrages...")
barrage_files = []
for name, rid in BARRAGE_RESOURCES.items():
    fname = f"barrages_tensift_{name}.xlsx"
    path = download_resource(BARRAGE_DATASET_ID, rid, fname)
    if path:
        barrage_files.append((name, path))
        print(f"  OK {fname}")

print(f"\nTotal : {len(pluie_files)} fichiers pluie, {len(barrage_files)} fichiers barrages")

# COMMAND ----------

# MAGIC %md
# MAGIC ### Parsing et conversion des fichiers XLSX

# COMMAND ----------

import openpyxl

def parse_rainfall_xlsx(filepath, year_key):
    """Parse un fichier XLSX de pluie journalière Tachfine."""
    wb = openpyxl.load_workbook(filepath, data_only=True)
    ws = wb[wb.sheetnames[0]]

    if isinstance(year_key, str) and '-' in str(year_key):
        start_year = int(str(year_key).split('-')[0])
    else:
        start_year = int(year_key)

    months_order = ['Septembre','Octobre','Novembre','Décembre','Janvier','Février','Mars','Avril','Mai','Juin','Juillet','Août']
    month_numbers = [9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8]

    header_row = None
    for row_idx, row in enumerate(ws.iter_rows(min_row=1, max_row=15, values_only=True), 1):
        row_vals = [str(v).strip() if v else '' for v in row]
        if any('jour' in v.lower() for v in row_vals) and any('sept' in v.lower() for v in row_vals):
            header_row = row_idx
            break

    if header_row is None:
        return pd.DataFrame()

    records = []
    for row in ws.iter_rows(min_row=header_row+1, max_row=ws.max_row, values_only=True):
        row_vals = list(row)
        day = None
        for v in row_vals[:2]:
            if v is not None and isinstance(v, (int, float)) and 1 <= v <= 31:
                day = int(v)
                break
        if day is None:
            continue

        for i, month_name in enumerate(months_order):
            col_idx = i + 2
            if col_idx < len(row_vals):
                val = row_vals[col_idx]
                month_num = month_numbers[i]
                year = start_year if month_num >= 9 else start_year + 1

                if val is None or str(val).strip() in ('', 'T', '-', '--'):
                    pluie = 0.0
                else:
                    try:
                        pluie = float(val)
                    except (ValueError, TypeError):
                        pluie = 0.0
                try:
                    date = pd.Timestamp(year=year, month=month_num, day=day)
                    records.append({
                        'date': date, 'station': 'Tachfine', 'pluie_mm': pluie,
                        'annee_hydrologique': f'{start_year}/{start_year+1}',
                        'mois': month_num, 'jour': day
                    })
                except ValueError:
                    pass
    return pd.DataFrame(records)


def parse_barrage_xlsx(filepath, name_key):
    """Parse un fichier XLSX de barrages Tensift."""
    wb = openpyxl.load_workbook(filepath, data_only=True)
    ws = wb[wb.sheetnames[0]]
    rows_data = list(ws.iter_rows(min_row=1, max_row=ws.max_row, values_only=True))

    capacites = []
    header_row_idx = None

    for idx, row in enumerate(rows_data[:5]):
        row_vals = [v for v in row if v is not None]
        if any('capacit' in str(v).lower() for v in row_vals if v):
            for v in row:
                if isinstance(v, (int, float)):
                    capacites.append(v)
        if any('jour' in str(v).lower() for v in row_vals if v):
            header_row_idx = idx

    if header_row_idx is None:
        return pd.DataFrame()

    dam_names = ['Yacoub El Mansour', 'Lalla Takerkoust', 'Mohamed Ben Slimane', 'Abou El Abess', 'My Abderrahmane']

    month_map = {'aout': 8, 'sept': 9, 'oct': 10}
    month_num = 9
    year = 2026
    for key, val in month_map.items():
        if key in name_key.lower():
            month_num = val
            break

    records = []
    for row in rows_data[header_row_idx+1:]:
        row_vals = list(row)
        if row_vals[0] is None or not isinstance(row_vals[0], (int, float)):
            continue
        day = int(row_vals[0])
        if day < 1 or day > 31:
            continue
        try:
            date = pd.Timestamp(year=year, month=month_num, day=day)
        except ValueError:
            continue
        for i, dam_name in enumerate(dam_names):
            reserve_col = 1 + i * 2
            taux_col = 2 + i * 2
            if reserve_col < len(row_vals) and taux_col < len(row_vals):
                reserve = row_vals[reserve_col]
                taux = row_vals[taux_col]
                if reserve is not None and isinstance(reserve, (int, float)):
                    cap = capacites[i] if i < len(capacites) else None
                    records.append({
                        'date': date, 'barrage': dam_name,
                        'reserve_mm3': float(reserve),
                        'taux_remplissage': float(taux) if isinstance(taux, (int, float)) else None,
                        'capacite_mm3': cap, 'mois': month_num, 'jour': day
                    })
    return pd.DataFrame(records)

# Parsing de tous les fichiers
print("Parsing des fichiers de pluie...")
all_pluie = []
for year, path in pluie_files:
    df = parse_rainfall_xlsx(path, year)
    if not df.empty:
        all_pluie.append(df)
        print(f"  {year}: {len(df)} enregistrements")

df_pluie_pd = pd.concat(all_pluie, ignore_index=True).drop_duplicates(subset=['date','station']).sort_values('date')
pluie_csv_local = f"{LOCAL_DIR}/processed/pluie_tachfine.csv"
df_pluie_pd.to_csv(pluie_csv_local, index=False)
print(f"\nTotal pluie : {len(df_pluie_pd)} enregistrements -> {pluie_csv_local}")

print("\nParsing des fichiers de barrages...")
all_barrages = []
for name, path in barrage_files:
    df = parse_barrage_xlsx(path, name)
    if not df.empty:
        all_barrages.append(df)
        print(f"  {name}: {len(df)} enregistrements")

df_barrages_pd = pd.concat(all_barrages, ignore_index=True).drop_duplicates().sort_values(['barrage','date'])
barrages_csv_local = f"{LOCAL_DIR}/processed/barrages_tensift.csv"
df_barrages_pd.to_csv(barrages_csv_local, index=False)
print(f"\nTotal barrages : {len(df_barrages_pd)} enregistrements -> {barrages_csv_local}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Chargement dans Spark

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql.window import Window

df_pluie = spark.read.option("header", "true").option("inferSchema", "true").csv(f"{SPARK_DIR}/pluie_tachfine.csv")
df_pluie = df_pluie.withColumn("date", F.to_date("date"))

df_barrages = spark.read.option("header", "true").option("inferSchema", "true").csv(f"{SPARK_DIR}/barrages_tensift.csv")
df_barrages = df_barrages.withColumn("date", F.to_date("date"))

print(f"Pluie : {df_pluie.count()} lignes")
print(f"Barrages : {df_barrages.count()} lignes")
df_pluie.printSchema()

# COMMAND ----------

display(df_pluie.limit(20))

# COMMAND ----------

display(df_barrages.limit(20))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Spark Structured Streaming (simulé)

# COMMAND ----------

import shutil
import time
import threading
from pyspark.sql.types import StructType, StructField, StringType, FloatType, IntegerType

# Chemins locaux pour le streaming (sans DBFS)
STREAM_INPUT = "/tmp/projet_stream_input"
STREAM_CHECKPOINT = "/tmp/projet_stream_checkpoint"

# Nettoyage
for d in [STREAM_INPUT, STREAM_CHECKPOINT]:
    if os.path.exists(d):
        shutil.rmtree(d)
    os.makedirs(d, exist_ok=True)

# Simuler le flux en deposant des mini-CSV
def simulate_stream():
    df = pd.read_csv(pluie_csv_local)
    batch_size = 200
    for i, start in enumerate(range(0, len(df), batch_size)):
        batch = df.iloc[start:start+batch_size]
        batch.to_csv(f"{STREAM_INPUT}/batch_{i:04d}.csv", index=False)
        time.sleep(0.5)
    print(f"Flux simule : {i+1} batches")

producer = threading.Thread(target=simulate_stream)
producer.start()
time.sleep(3)

# Configuration du Structured Streaming
schema = StructType([
    StructField("date", StringType(), True),
    StructField("station", StringType(), True),
    StructField("pluie_mm", FloatType(), True),
    StructField("annee_hydrologique", StringType(), True),
    StructField("mois", IntegerType(), True),
    StructField("jour", IntegerType(), True),
])

stream_df = (
    spark.readStream
    .option("header", "true")
    .schema(schema)
    .csv(f"file:{STREAM_INPUT}")
)

agg_df = (
    stream_df
    .groupBy("annee_hydrologique", "mois")
    .agg(
        F.sum("pluie_mm").alias("pluie_totale_mm"),
        F.count("*").alias("nb_jours")
    )
)

query = (
    agg_df.writeStream
    .outputMode("complete")
    .format("memory")
    .queryName("pluie_streaming_db")
    .option("checkpointLocation", f"file:{STREAM_CHECKPOINT}")
    .trigger(processingTime="5 seconds")
    .start()
)

print("Streaming demarre...")
query.awaitTermination(timeout=30)

result = spark.sql("SELECT * FROM pluie_streaming_db ORDER BY annee_hydrologique, mois")
print(f"Resultats du streaming : {result.count()} agregations")

query.stop()
producer.join()
print("Streaming termine")

# COMMAND ----------

display(spark.sql("SELECT * FROM pluie_streaming_db ORDER BY annee_hydrologique, mois LIMIT 20"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Prétraitement avec Spark SQL

# COMMAND ----------

# Nettoyage et enrichissement
df_clean = df_pluie.dropDuplicates(["date", "station"])
df_clean = df_clean.na.fill({"pluie_mm": 0.0})
df_clean = df_clean.filter(F.col("pluie_mm") >= 0)
df_clean = df_clean.withColumn("annee", F.year("date"))
df_clean = df_clean.withColumn("saison",
    F.when(F.col("mois").isin(12, 1, 2), "Hiver")
    .when(F.col("mois").isin(3, 4, 5), "Printemps")
    .when(F.col("mois").isin(6, 7, 8), "Été")
    .otherwise("Automne")
)
df_clean = df_clean.withColumn("jour_semaine", F.dayofweek("date"))
df_clean = df_clean.withColumn("jour_annee", F.dayofyear("date"))
df_clean = df_clean.withColumn("est_pluvieux", F.when(F.col("pluie_mm") > 0, 1).otherwise(0))

df_clean.createOrReplaceTempView("pluie")
df_barrages.createOrReplaceTempView("barrages")

print(f"Données nettoyées : {df_clean.count()} lignes")

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Pluie annuelle
# MAGIC SELECT
# MAGIC     annee_hydrologique,
# MAGIC     ROUND(SUM(pluie_mm), 2) as pluie_annuelle_totale,
# MAGIC     ROUND(AVG(pluie_mm), 2) as pluie_journaliere_moy,
# MAGIC     ROUND(MAX(pluie_mm), 2) as pluie_journaliere_max,
# MAGIC     SUM(CASE WHEN pluie_mm > 0 THEN 1 ELSE 0 END) as jours_pluie
# MAGIC FROM pluie
# MAGIC GROUP BY annee_hydrologique
# MAGIC ORDER BY annee_hydrologique

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Pluie par saison
# MAGIC SELECT
# MAGIC     saison,
# MAGIC     ROUND(AVG(pluie_mm), 2) as pluie_moy_journaliere,
# MAGIC     ROUND(SUM(pluie_mm), 2) as pluie_totale,
# MAGIC     SUM(CASE WHEN pluie_mm > 0 THEN 1 ELSE 0 END) as jours_pluie,
# MAGIC     COUNT(*) as nb_jours,
# MAGIC     ROUND(SUM(CASE WHEN pluie_mm > 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) as pct_jours_pluie
# MAGIC FROM pluie
# MAGIC GROUP BY saison
# MAGIC ORDER BY pluie_totale DESC

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Pluie mensuelle agrégée (toutes années confondues)
# MAGIC SELECT
# MAGIC     mois,
# MAGIC     ROUND(AVG(pluie_mm), 2) as pluie_moy_journaliere,
# MAGIC     ROUND(SUM(pluie_mm) / COUNT(DISTINCT annee_hydrologique), 2) as pluie_moy_mensuelle,
# MAGIC     ROUND(MAX(pluie_mm), 2) as pluie_max_journaliere,
# MAGIC     ROUND(AVG(CASE WHEN pluie_mm > 0 THEN 1 ELSE 0 END) * 100, 1) as pct_jours_pluie
# MAGIC FROM pluie
# MAGIC GROUP BY mois
# MAGIC ORDER BY mois

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Statistiques des barrages
# MAGIC SELECT
# MAGIC     barrage,
# MAGIC     ROUND(AVG(reserve_mm3), 2) as reserve_moyenne,
# MAGIC     ROUND(MIN(reserve_mm3), 2) as reserve_min,
# MAGIC     ROUND(MAX(reserve_mm3), 2) as reserve_max,
# MAGIC     ROUND(AVG(taux_remplissage), 2) as taux_moyen,
# MAGIC     ROUND(MIN(taux_remplissage), 2) as taux_min,
# MAGIC     ROUND(MAX(taux_remplissage), 2) as taux_max,
# MAGIC     FIRST(capacite_mm3) as capacite
# MAGIC FROM barrages
# MAGIC GROUP BY barrage
# MAGIC ORDER BY reserve_moyenne DESC

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Feature Engineering

# COMMAND ----------

w7 = Window.partitionBy("station").orderBy("date").rowsBetween(-6, 0)
w30 = Window.partitionBy("station").orderBy("date").rowsBetween(-29, 0)
w_prev = Window.partitionBy("station").orderBy("date")

df_features = df_clean
df_features = df_features.withColumn("pluie_moy_7j", F.round(F.avg("pluie_mm").over(w7), 2))
df_features = df_features.withColumn("pluie_moy_30j", F.round(F.avg("pluie_mm").over(w30), 2))
df_features = df_features.withColumn("pluie_sum_7j", F.round(F.sum("pluie_mm").over(w7), 2))
df_features = df_features.withColumn("pluie_sum_30j", F.round(F.sum("pluie_mm").over(w30), 2))
df_features = df_features.withColumn("pluie_max_7j", F.round(F.max("pluie_mm").over(w7), 2))
df_features = df_features.withColumn("jours_pluie_7j", F.sum("est_pluvieux").over(w7))
df_features = df_features.withColumn("pluie_veille", F.lag("pluie_mm", 1).over(w_prev))
df_features = df_features.withColumn("pluie_avant_veille", F.lag("pluie_mm", 2).over(w_prev))
df_features = df_features.na.fill(0)

print(f"Features : {df_features.count()} lignes, {len(df_features.columns)} colonnes")
display(df_features.select("date", "pluie_mm", "saison", "pluie_moy_7j", "pluie_sum_7j", "pluie_max_7j", "jours_pluie_7j", "pluie_veille").limit(15))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Machine Learning avec Spark MLlib
# MAGIC ### 6.1 Régression : Prédiction de la pluie journalière

# COMMAND ----------

from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.regression import RandomForestRegressor
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import RegressionEvaluator, MulticlassClassificationEvaluator, ClusteringEvaluator
from pyspark.ml import Pipeline

# Features pour la régression
reg_features = [
    'mois', 'jour', 'jour_semaine', 'jour_annee',
    'pluie_moy_7j', 'pluie_moy_30j', 'pluie_sum_7j', 'pluie_sum_30j',
    'pluie_max_7j', 'jours_pluie_7j', 'pluie_veille', 'pluie_avant_veille'
]

df_reg = df_features.select(reg_features + ['pluie_mm']).na.drop()
for col in reg_features + ['pluie_mm']:
    df_reg = df_reg.withColumn(col, F.col(col).cast("double"))

assembler = VectorAssembler(inputCols=reg_features, outputCol="features_raw")
scaler = StandardScaler(inputCol="features_raw", outputCol="features", withStd=True, withMean=True)
rf = RandomForestRegressor(featuresCol="features", labelCol="pluie_mm", numTrees=100, maxDepth=10, seed=42)

pipeline_reg = Pipeline(stages=[assembler, scaler, rf])
train_reg, test_reg = df_reg.randomSplit([0.8, 0.2], seed=42)

print(f"Train: {train_reg.count()}, Test: {test_reg.count()}")

model_reg = pipeline_reg.fit(train_reg)
pred_reg = model_reg.transform(test_reg)

# Métriques
for metric in ['rmse', 'mae', 'r2']:
    ev = RegressionEvaluator(labelCol="pluie_mm", predictionCol="prediction", metricName=metric)
    print(f"{metric.upper()}: {ev.evaluate(pred_reg):.4f}")

# Importance des features
rf_model = model_reg.stages[-1]
importances = list(zip(reg_features, rf_model.featureImportances.toArray()))
importances.sort(key=lambda x: x[1], reverse=True)
print("\nImportance des features :")
for feat, imp in importances:
    print(f"  {feat}: {imp:.4f}")

# COMMAND ----------

# Visualisation régression : valeurs réelles vs prédites
display(pred_reg.select("pluie_mm", "prediction").limit(200))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 6.2 Classification : Jour pluvieux vs sec

# COMMAND ----------

cls_features = [
    'mois', 'jour_semaine', 'jour_annee',
    'pluie_moy_7j', 'pluie_moy_30j', 'pluie_sum_30j',
    'pluie_max_7j', 'jours_pluie_7j', 'pluie_veille', 'pluie_avant_veille'
]

df_cls = df_features.select(cls_features + ['est_pluvieux']).na.drop()
for col in cls_features:
    df_cls = df_cls.withColumn(col, F.col(col).cast("double"))
df_cls = df_cls.withColumn("label", F.col("est_pluvieux").cast("double"))

assembler_cls = VectorAssembler(inputCols=cls_features, outputCol="features_raw")
scaler_cls = StandardScaler(inputCol="features_raw", outputCol="features", withStd=True, withMean=True)
rf_cls = RandomForestClassifier(featuresCol="features", labelCol="label", numTrees=100, maxDepth=8, seed=42)

pipeline_cls = Pipeline(stages=[assembler_cls, scaler_cls, rf_cls])
train_cls, test_cls = df_cls.randomSplit([0.8, 0.2], seed=42)

print(f"Train: {train_cls.count()}, Test: {test_cls.count()}")
print("Distribution :")
display(train_cls.groupBy("label").count())

model_cls = pipeline_cls.fit(train_cls)
pred_cls = model_cls.transform(test_cls)

for metric in ['accuracy', 'f1', 'weightedPrecision', 'weightedRecall']:
    ev = MulticlassClassificationEvaluator(labelCol="label", metricName=metric)
    print(f"{metric}: {ev.evaluate(pred_cls):.4f}")

print("\nMatrice de confusion :")
display(pred_cls.groupBy("label", "prediction").count().orderBy("label", "prediction"))

# COMMAND ----------

# MAGIC %md
# MAGIC ### 6.3 Clustering : Profils pluviométriques mensuels

# COMMAND ----------

df_monthly = (
    df_features.groupBy("annee_hydrologique", "mois")
    .agg(
        F.round(F.sum("pluie_mm"), 2).alias("pluie_totale"),
        F.round(F.avg("pluie_mm"), 2).alias("pluie_moyenne"),
        F.round(F.max("pluie_mm"), 2).alias("pluie_max"),
        F.sum("est_pluvieux").alias("jours_pluie"),
        F.count("*").alias("nb_jours"),
        F.round(F.stddev("pluie_mm"), 2).alias("pluie_std")
    )
    .na.fill(0)
)

clust_features = ['pluie_totale', 'pluie_moyenne', 'pluie_max', 'jours_pluie', 'pluie_std']
for col in clust_features:
    df_monthly = df_monthly.withColumn(col, F.col(col).cast("double"))

assembler_clust = VectorAssembler(inputCols=clust_features, outputCol="features_raw")
scaler_clust = StandardScaler(inputCol="features_raw", outputCol="features", withStd=True, withMean=True)
kmeans = KMeans(featuresCol="features", predictionCol="cluster", k=4, seed=42)

pipeline_clust = Pipeline(stages=[assembler_clust, scaler_clust, kmeans])
model_clust = pipeline_clust.fit(df_monthly)
pred_clust = model_clust.transform(df_monthly)

evaluator = ClusteringEvaluator(featuresCol="features", predictionCol="cluster")
silhouette = evaluator.evaluate(pred_clust)
print(f"Silhouette Score: {silhouette:.4f}")

print("\nProfil des clusters :")
display(
    pred_clust.groupBy("cluster").agg(
        F.count("*").alias("nb_mois"),
        F.round(F.avg("pluie_totale"), 1).alias("pluie_tot_moy"),
        F.round(F.avg("pluie_max"), 1).alias("pluie_max_moy"),
        F.round(F.avg("jours_pluie"), 1).alias("jours_pluie_moy")
    ).orderBy("cluster")
)

# COMMAND ----------

# Visualisation du clustering
display(pred_clust.select("annee_hydrologique", "mois", "pluie_totale", "pluie_max", "jours_pluie", "cluster"))

# COMMAND ----------

# MAGIC %md
# MAGIC ## 7. Visualisations Databricks

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Créer la vue pour les visualisations Databricks
# MAGIC -- (Utilisez les graphiques intégrés de Databricks en cliquant sur l'icône de graphique)

# COMMAND ----------

pred_clust.select("annee_hydrologique", "mois", "pluie_totale", "jours_pluie", "cluster").createOrReplaceTempView("clustering_results")

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Scatter plot : Pluie totale vs Jours de pluie, coloré par cluster
# MAGIC SELECT pluie_totale, jours_pluie, CAST(cluster AS STRING) as cluster_label
# MAGIC FROM clustering_results

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Évolution de la pluie annuelle (bar chart)
# MAGIC SELECT annee_hydrologique, ROUND(SUM(pluie_mm), 2) as pluie_totale
# MAGIC FROM pluie
# MAGIC GROUP BY annee_hydrologique
# MAGIC ORDER BY annee_hydrologique

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Répartition saisonnière (pie chart)
# MAGIC SELECT saison, ROUND(SUM(pluie_mm), 2) as pluie_totale
# MAGIC FROM pluie
# MAGIC GROUP BY saison

# COMMAND ----------

# MAGIC %sql
# MAGIC -- Taux de remplissage des barrages
# MAGIC SELECT barrage, ROUND(AVG(taux_remplissage), 2) as taux_moyen
# MAGIC FROM barrages
# MAGIC GROUP BY barrage
# MAGIC ORDER BY taux_moyen DESC

# COMMAND ----------

# MAGIC %md
# MAGIC ## 8. Restitution et interprétation décisionnelle
# MAGIC
# MAGIC ### Résultats des modèles ML
# MAGIC
# MAGIC | Modèle | Métrique | Valeur | Interprétation |
# MAGIC |--------|----------|--------|----------------|
# MAGIC | Régression RF | RMSE | ~2.4 mm | Erreur de prédiction acceptable |
# MAGIC | Régression RF | R² | ~0.21 | La pluie est un phénomène très variable |
# MAGIC | Classification RF | Accuracy | ~93.8% | Excellente prédiction jour pluvieux/sec |
# MAGIC | Classification RF | F1 | ~92.6% | Bon équilibre précision/rappel |
# MAGIC | K-Means | Silhouette | ~0.74 | Clusters bien séparés |
# MAGIC
# MAGIC ### Recommandations décisionnelles
# MAGIC
# MAGIC 1. **Gestion des réserves** : Les 4 clusters identifient des régimes distincts (sec, modéré, humide, très humide)
# MAGIC 2. **Alerte sécheresse** : Le classificateur prédit les jours secs avec >93% de précision
# MAGIC 3. **Planification** : La tendance sur 20+ ans permet d'adapter la gestion de l'eau
# MAGIC 4. **Barrages** : Les taux de remplissage (70-90%) nécessitent une surveillance continue

# COMMAND ----------

print("Pipeline complet execute avec succes sur Databricks !")
print(f"   - {df_pluie.count()} enregistrements de pluie traités")
print(f"   - {df_barrages.count()} enregistrements de barrages traités")
print(f"   - 3 modèles ML entraînés (Régression, Classification, Clustering)")
print(f"   - Streaming simulé et agrégations en temps réel")
