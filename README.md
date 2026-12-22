# HydroInsight : Big Data et machine learning sur les précipitations et les barrages

Pipeline Apache Spark qui analyse 25 ans de pluie journalière au barrage Youssef Ben Tachfine (2000-2024) et la situation des barrages du bassin du Tensift, entraîne des modèles de **machine learning** avec Spark MLlib (prédiction de la pluie, détection des jours pluvieux, profils pluviométriques), puis présente les résultats dans une application Streamlit d'aide à la décision.

Projet en binôme du module *Processus décisionnel Big Data* (EMSI, 5IIR IA & Data) : [Mohamed Lemine](https://github.com/MohamedLemine1x) et [Aymen Nadir](https://github.com/aymennadir).

![Accueil de l'application](docs/screenshots/accueil.png)

## Données

Données ouvertes de [data.gov.ma](https://data.gov.ma) :
- [Pluie journalière du barrage Y.B. Tachfine](https://data.gov.ma/data/fr/dataset/pluie-journaliere-du-barrage-y-b-tachfine-1967-2024) : 7 670 relevés journaliers ;
- [Situation journalière des barrages du bassin du Tensift](https://data.gov.ma/data/fr/dataset/situation-journaliere-des-barrages-dans-le-bassin-du-tensift) : 5 barrages, août à octobre 2026.

Les fichiers XLSX d'origine sont dans `data/raw/`, les CSV consolidés dans `data/processed/`.

## Pipeline

1. **Préparation** (`src/data_preparation.py`) : conversion des fichiers XLSX en CSV consolidés.
2. **Spark SQL** (`src/spark_sql_processing.py`) : nettoyage, agrégations annuelles, mensuelles et saisonnières, statistiques des barrages, variables glissantes (cumuls et moyennes sur 7 et 30 jours).
3. **Spark MLlib** (`src/spark_ml.py`) : régression de la pluie du jour, classification jour pluvieux ou sec (Random Forest), clustering des profils mensuels (K-Means).
4. **Structured Streaming** (`src/spark_streaming.py`) : simulation d'un flux de relevés et agrégation en continu avec checkpoint.
5. **Application Streamlit** (`app.py`) : exploration, barrages, streaming, résultats des modèles et page d'aide à la décision.

Une version Databricks du pipeline est dans `notebooks/databricks_pipeline.py`, et une version notebook dans `notebooks/pipeline_complet.ipynb`.

## Résultats du machine learning

| Modèle | Résultat |
|---|---|
| Clustering K-Means (k = 4) | silhouette 0,74 |
| Classification Random Forest | exactitude 93,8 %, F1 pondéré 92,6 % |
| Régression de la pluie du jour | R² 0,21, MAE 0,45 mm |

L'exactitude de la classification est à lire avec prudence : 93 % des jours sont secs. Sur les 107 jours pluvieux du jeu de test, le modèle en détecte 30 (rappel de 28 % sur cette classe, précision de 70 %). Prédire la pluie d'un jour à partir des seuls relevés passés reste difficile, ce que confirme le R² modeste de la régression.

![Résultats de la classification](docs/screenshots/ml_classif.png)

## Lancer le projet

Prérequis : Python 3.11, Java 8, 11 ou 17 (pour Spark).

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux / macOS : source .venv/bin/activate
pip install -r requirements.txt

python src/data_preparation.py
python src/spark_sql_processing.py
python src/spark_ml.py
python src/spark_streaming.py   # facultatif : simulation du flux

streamlit run app.py
```

Les résultats déjà calculés sont fournis dans `data/processed/spark_results/` et les modèles dans `models/` : l'application peut être lancée directement avec `streamlit run app.py`.

## Captures

| Exploration | Barrages | Aide à la décision |
|---|---|---|
| ![](docs/screenshots/exploration.png) | ![](docs/screenshots/barrages.png) | ![](docs/screenshots/decision.png) |

## Technologies

PySpark, Spark SQL, Spark MLlib, Structured Streaming, Databricks, pandas, Streamlit, Plotly.
