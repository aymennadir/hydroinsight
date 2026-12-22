"""
Module Spark SQL : nettoyage, transformation et agrégations des données.
"""
import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')


def load_pluie_data(spark):
    df = spark.read.option("header", "true").option("inferSchema", "true").csv(
        os.path.join(PROCESSED_DIR, 'pluie_tachfine.csv')
    )
    df = df.withColumn("date", F.to_date("date"))
    return df


def load_barrages_data(spark):
    df = spark.read.option("header", "true").option("inferSchema", "true").csv(
        os.path.join(PROCESSED_DIR, 'barrages_tensift.csv')
    )
    df = df.withColumn("date", F.to_date("date"))
    return df


def clean_pluie_data(df):
    """Nettoyage des données de pluie."""
    df = df.dropDuplicates(["date", "station"])
    df = df.na.fill({"pluie_mm": 0.0})
    df = df.filter(F.col("pluie_mm") >= 0)
    df = df.withColumn("annee", F.year("date"))
    df = df.withColumn("saison",
        F.when(F.col("mois").isin(12, 1, 2), "Hiver")
        .when(F.col("mois").isin(3, 4, 5), "Printemps")
        .when(F.col("mois").isin(6, 7, 8), "Été")
        .otherwise("Automne")
    )
    df = df.withColumn("jour_semaine", F.dayofweek("date"))
    df = df.withColumn("jour_annee", F.dayofyear("date"))
    df = df.withColumn("est_pluvieux", F.when(F.col("pluie_mm") > 0, 1).otherwise(0))
    return df


def compute_aggregations(spark, df_pluie):
    """Requêtes et agrégations Spark SQL."""
    df_pluie.createOrReplaceTempView("pluie")

    pluie_mensuelle = spark.sql("""
        SELECT
            annee_hydrologique,
            mois,
            ROUND(SUM(pluie_mm), 2) as pluie_totale,
            ROUND(AVG(pluie_mm), 2) as pluie_moyenne,
            ROUND(MAX(pluie_mm), 2) as pluie_max,
            SUM(CASE WHEN pluie_mm > 0 THEN 1 ELSE 0 END) as jours_pluie,
            COUNT(*) as nb_jours
        FROM pluie
        GROUP BY annee_hydrologique, mois
        ORDER BY annee_hydrologique, mois
    """)

    pluie_annuelle = spark.sql("""
        SELECT
            annee_hydrologique,
            ROUND(SUM(pluie_mm), 2) as pluie_annuelle_totale,
            ROUND(AVG(pluie_mm), 2) as pluie_journaliere_moy,
            ROUND(MAX(pluie_mm), 2) as pluie_journaliere_max,
            SUM(CASE WHEN pluie_mm > 0 THEN 1 ELSE 0 END) as jours_pluie_total,
            COUNT(*) as nb_jours_total
        FROM pluie
        GROUP BY annee_hydrologique
        ORDER BY annee_hydrologique
    """)

    pluie_saisonniere = spark.sql("""
        SELECT
            saison,
            ROUND(AVG(pluie_mm), 2) as pluie_moy_journaliere,
            ROUND(SUM(pluie_mm), 2) as pluie_totale,
            SUM(CASE WHEN pluie_mm > 0 THEN 1 ELSE 0 END) as jours_pluie,
            COUNT(*) as nb_jours,
            ROUND(SUM(CASE WHEN pluie_mm > 0 THEN 1 ELSE 0 END) * 100.0 / COUNT(*), 1) as pct_jours_pluie
        FROM pluie
        GROUP BY saison
        ORDER BY pluie_totale DESC
    """)

    return {
        'mensuelle': pluie_mensuelle,
        'annuelle': pluie_annuelle,
        'saisonniere': pluie_saisonniere,
    }


def add_features(df_pluie):
    """Ajout de features pour le ML via Spark SQL."""
    w7 = Window.partitionBy("station").orderBy("date").rowsBetween(-6, 0)
    w30 = Window.partitionBy("station").orderBy("date").rowsBetween(-29, 0)
    w_prev = Window.partitionBy("station").orderBy("date")

    df = df_pluie
    df = df.withColumn("pluie_moy_7j", F.round(F.avg("pluie_mm").over(w7), 2))
    df = df.withColumn("pluie_moy_30j", F.round(F.avg("pluie_mm").over(w30), 2))
    df = df.withColumn("pluie_sum_7j", F.round(F.sum("pluie_mm").over(w7), 2))
    df = df.withColumn("pluie_sum_30j", F.round(F.sum("pluie_mm").over(w30), 2))
    df = df.withColumn("pluie_max_7j", F.round(F.max("pluie_mm").over(w7), 2))
    df = df.withColumn("jours_pluie_7j", F.sum("est_pluvieux").over(w7))
    df = df.withColumn("pluie_veille", F.lag("pluie_mm", 1).over(w_prev))
    df = df.withColumn("pluie_avant_veille", F.lag("pluie_mm", 2).over(w_prev))
    df = df.na.fill(0)

    return df


def compute_barrage_stats(spark, df_barrages):
    """Statistiques sur les barrages."""
    df_barrages.createOrReplaceTempView("barrages")

    stats = spark.sql("""
        SELECT
            barrage,
            ROUND(AVG(reserve_mm3), 2) as reserve_moyenne,
            ROUND(MIN(reserve_mm3), 2) as reserve_min,
            ROUND(MAX(reserve_mm3), 2) as reserve_max,
            ROUND(AVG(taux_remplissage), 2) as taux_moyen,
            ROUND(MIN(taux_remplissage), 2) as taux_min,
            ROUND(MAX(taux_remplissage), 2) as taux_max,
            FIRST(capacite_mm3) as capacite
        FROM barrages
        GROUP BY barrage
        ORDER BY reserve_moyenne DESC
    """)
    return stats


def save_results(aggregations, barrage_stats):
    """Sauvegarde des résultats en CSV."""
    output_dir = os.path.join(PROCESSED_DIR, 'spark_results')
    os.makedirs(output_dir, exist_ok=True)

    for name, df in aggregations.items():
        path = os.path.join(output_dir, f'pluie_{name}.csv')
        df.toPandas().to_csv(path, index=False)
        print(f"  Sauvegardé : {path}")

    if barrage_stats is not None:
        path = os.path.join(output_dir, 'barrages_stats.csv')
        barrage_stats.toPandas().to_csv(path, index=False)
        print(f"  Sauvegardé : {path}")


if __name__ == '__main__':
    spark = (
        SparkSession.builder
        .appName("SparkSQL_Pluie_Barrages")
        .master("local[*]")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    print("=== CHARGEMENT DES DONNÉES ===")
    df_pluie = load_pluie_data(spark)
    df_pluie = clean_pluie_data(df_pluie)
    print(f"Pluie : {df_pluie.count()} lignes")
    df_pluie.printSchema()

    df_barrages = load_barrages_data(spark)
    print(f"Barrages : {df_barrages.count()} lignes")

    print("\n=== AGRÉGATIONS SPARK SQL ===")
    aggregations = compute_aggregations(spark, df_pluie)
    for name, agg_df in aggregations.items():
        print(f"\n--- {name.upper()} ---")
        agg_df.show(10)

    print("\n=== STATISTIQUES BARRAGES ===")
    barrage_stats = compute_barrage_stats(spark, df_barrages)
    barrage_stats.show()

    print("\n=== FEATURES ENGINEERING ===")
    df_features = add_features(df_pluie)
    df_features.show(10)
    features_path = os.path.join(PROCESSED_DIR, 'pluie_features.csv')
    df_features.toPandas().to_csv(features_path, index=False)
    print(f"Features sauvegardées : {features_path}")

    print("\n=== SAUVEGARDE DES RÉSULTATS ===")
    save_results(aggregations, barrage_stats)

    spark.stop()
