"""
Module Spark MLlib : modèles de machine learning.
1. Régression : prédiction de la pluie journalière
2. Classification : jour pluvieux ou sec
3. Clustering : regroupement des profils pluviométriques mensuels
"""
import os
import json
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler, StringIndexer
from pyspark.ml.regression import RandomForestRegressor, GBTRegressor
from pyspark.ml.classification import RandomForestClassifier, LogisticRegression
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import (
    RegressionEvaluator, MulticlassClassificationEvaluator, ClusteringEvaluator
)
from pyspark.ml import Pipeline

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODELS_DIR, exist_ok=True)


def prepare_features(spark):
    """Charge et prépare les features pour le ML."""
    features_path = os.path.join(PROCESSED_DIR, 'pluie_features.csv')
    if not os.path.exists(features_path):
        from spark_sql_processing import load_pluie_data, clean_pluie_data, add_features
        df = load_pluie_data(spark)
        df = clean_pluie_data(df)
        df = add_features(df)
        df.toPandas().to_csv(features_path, index=False)
    else:
        df = spark.read.option("header", "true").option("inferSchema", "true").csv(features_path)
        df = df.withColumn("date", F.to_date("date"))

    return df


def regression_model(spark, df):
    """Régression : prédire la quantité de pluie à partir des features temporelles et historiques."""
    print("\n" + "=" * 60)
    print("RÉGRESSION : Prédiction de la pluie journalière")
    print("=" * 60)

    feature_cols = [
        'mois', 'jour', 'jour_semaine', 'jour_annee',
        'pluie_moy_7j', 'pluie_moy_30j', 'pluie_sum_7j', 'pluie_sum_30j',
        'pluie_max_7j', 'jours_pluie_7j', 'pluie_veille', 'pluie_avant_veille'
    ]

    df_ml = df.select(feature_cols + ['pluie_mm']).na.drop()
    for col in feature_cols + ['pluie_mm']:
        df_ml = df_ml.withColumn(col, F.col(col).cast("double"))

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_raw")
    scaler = StandardScaler(inputCol="features_raw", outputCol="features",
                            withStd=True, withMean=True)

    rf = RandomForestRegressor(
        featuresCol="features", labelCol="pluie_mm",
        numTrees=100, maxDepth=10, seed=42
    )

    pipeline = Pipeline(stages=[assembler, scaler, rf])
    train_df, test_df = df_ml.randomSplit([0.8, 0.2], seed=42)

    print(f"Train: {train_df.count()}, Test: {test_df.count()}")

    model = pipeline.fit(train_df)
    predictions = model.transform(test_df)

    evaluators = {
        'RMSE': RegressionEvaluator(labelCol="pluie_mm", predictionCol="prediction", metricName="rmse"),
        'MAE': RegressionEvaluator(labelCol="pluie_mm", predictionCol="prediction", metricName="mae"),
        'R2': RegressionEvaluator(labelCol="pluie_mm", predictionCol="prediction", metricName="r2"),
    }

    results = {}
    for name, evaluator in evaluators.items():
        value = evaluator.evaluate(predictions)
        results[name] = round(value, 4)
        print(f"  {name}: {results[name]}")

    rf_model = model.stages[-1]
    importances = rf_model.featureImportances.toArray()
    feature_importance = sorted(
        zip(feature_cols, importances), key=lambda x: x[1], reverse=True
    )
    print("\n  Importance des features:")
    for feat, imp in feature_importance:
        print(f"    {feat}: {imp:.4f}")

    results['feature_importance'] = {f: round(float(v), 4) for f, v in feature_importance}
    model.write().overwrite().save(os.path.join(MODELS_DIR, 'regression_rf'))

    return results, predictions


def classification_model(spark, df):
    """Classification : prédire si un jour sera pluvieux ou sec."""
    print("\n" + "=" * 60)
    print("CLASSIFICATION : Jour pluvieux vs sec")
    print("=" * 60)

    feature_cols = [
        'mois', 'jour_semaine', 'jour_annee',
        'pluie_moy_7j', 'pluie_moy_30j', 'pluie_sum_30j',
        'pluie_max_7j', 'jours_pluie_7j', 'pluie_veille', 'pluie_avant_veille'
    ]

    df_ml = df.select(feature_cols + ['est_pluvieux']).na.drop()
    for col in feature_cols:
        df_ml = df_ml.withColumn(col, F.col(col).cast("double"))
    df_ml = df_ml.withColumn("label", F.col("est_pluvieux").cast("double"))

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_raw")
    scaler = StandardScaler(inputCol="features_raw", outputCol="features",
                            withStd=True, withMean=True)
    classifier = RandomForestClassifier(
        featuresCol="features", labelCol="label",
        numTrees=100, maxDepth=8, seed=42
    )

    pipeline = Pipeline(stages=[assembler, scaler, classifier])
    train_df, test_df = df_ml.randomSplit([0.8, 0.2], seed=42)

    print(f"Train: {train_df.count()}, Test: {test_df.count()}")
    print(f"Distribution label (train):")
    train_df.groupBy("label").count().show()

    model = pipeline.fit(train_df)
    predictions = model.transform(test_df)

    evaluators = {
        'Accuracy': MulticlassClassificationEvaluator(labelCol="label", metricName="accuracy"),
        'F1': MulticlassClassificationEvaluator(labelCol="label", metricName="f1"),
        'Precision': MulticlassClassificationEvaluator(labelCol="label", metricName="weightedPrecision"),
        'Recall': MulticlassClassificationEvaluator(labelCol="label", metricName="weightedRecall"),
    }

    results = {}
    for name, evaluator in evaluators.items():
        value = evaluator.evaluate(predictions)
        results[name] = round(value, 4)
        print(f"  {name}: {results[name]}")

    print("\n  Matrice de confusion:")
    predictions.groupBy("label", "prediction").count().orderBy("label", "prediction").show()

    model.write().overwrite().save(os.path.join(MODELS_DIR, 'classification_rf'))
    return results, predictions


def clustering_model(spark, df):
    """Clustering : regrouper les profils pluviométriques mensuels."""
    print("\n" + "=" * 60)
    print("CLUSTERING : Profils pluviométriques mensuels")
    print("=" * 60)

    df_monthly = (
        df.groupBy("annee_hydrologique", "mois")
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

    for col in ['pluie_totale', 'pluie_moyenne', 'pluie_max', 'jours_pluie', 'pluie_std']:
        df_monthly = df_monthly.withColumn(col, F.col(col).cast("double"))

    feature_cols = ['pluie_totale', 'pluie_moyenne', 'pluie_max', 'jours_pluie', 'pluie_std']
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features_raw")
    scaler = StandardScaler(inputCol="features_raw", outputCol="features",
                            withStd=True, withMean=True)

    kmeans = KMeans(featuresCol="features", predictionCol="cluster", k=4, seed=42)

    pipeline = Pipeline(stages=[assembler, scaler, kmeans])
    model = pipeline.fit(df_monthly)
    predictions = model.transform(df_monthly)

    evaluator = ClusteringEvaluator(featuresCol="features", predictionCol="cluster")
    silhouette = evaluator.evaluate(predictions)
    print(f"  Silhouette Score: {silhouette:.4f}")

    print("\n  Profil des clusters:")
    cluster_profiles = (
        predictions.groupBy("cluster")
        .agg(
            F.count("*").alias("nb_mois"),
            F.round(F.avg("pluie_totale"), 1).alias("pluie_tot_moy"),
            F.round(F.avg("pluie_max"), 1).alias("pluie_max_moy"),
            F.round(F.avg("jours_pluie"), 1).alias("jours_pluie_moy"),
        )
        .orderBy("cluster")
    )
    cluster_profiles.show()

    results = {
        'silhouette': round(silhouette, 4),
        'k': 4,
        'cluster_sizes': predictions.groupBy("cluster").count().toPandas().set_index("cluster")["count"].to_dict()
    }

    model.write().overwrite().save(os.path.join(MODELS_DIR, 'clustering_kmeans'))

    predictions_path = os.path.join(PROCESSED_DIR, 'spark_results', 'clustering_results.csv')
    os.makedirs(os.path.dirname(predictions_path), exist_ok=True)
    predictions.select(
        "annee_hydrologique", "mois", "pluie_totale", "pluie_moyenne",
        "pluie_max", "jours_pluie", "cluster"
    ).toPandas().to_csv(predictions_path, index=False)

    return results, predictions


def run_all_models(spark):
    """Exécute tous les modèles ML."""
    df = prepare_features(spark)
    print(f"Dataset chargé : {df.count()} lignes")

    reg_results, _ = regression_model(spark, df)
    cls_results, _ = classification_model(spark, df)
    clust_results, _ = clustering_model(spark, df)

    all_results = {
        'regression': reg_results,
        'classification': cls_results,
        'clustering': clust_results
    }

    results_path = os.path.join(PROCESSED_DIR, 'spark_results', 'ml_results.json')
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\nRésultats sauvegardés : {results_path}")

    return all_results


if __name__ == '__main__':
    spark = (
        SparkSession.builder
        .appName("SparkML_Pluie")
        .master("local[*]")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    results = run_all_models(spark)

    print("\n" + "=" * 60)
    print("RÉSUMÉ DES RÉSULTATS ML")
    print("=" * 60)
    print(json.dumps(results, indent=2, default=str))

    spark.stop()
