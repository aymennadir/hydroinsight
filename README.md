# HydroInsight: Big Data and machine learning on rainfall and dams

An Apache Spark pipeline that analyzes 25 years of daily rainfall at the Youssef Ben Tachfine dam (2000-2024) and the status of the dams in the Tensift basin, trains **machine learning** models with Spark MLlib (rainfall prediction, rainy-day detection, rainfall profiles), then presents the results in a Streamlit decision-support app.

Two-person project for the *Big Data Decision Process* course (EMSI, 5IIR AI & Data): [Mohamed Lemine](https://github.com/MohamedLemine1x) and [Aymen Nadir](https://github.com/aymennadir).

![App home page](docs/screenshots/accueil.png)

## Data

Open data from [data.gov.ma](https://data.gov.ma):
- [Daily rainfall at the Y.B. Tachfine dam](https://data.gov.ma/data/fr/dataset/pluie-journaliere-du-barrage-y-b-tachfine-1967-2024): 7,670 daily readings;
- [Daily status of the dams in the Tensift basin](https://data.gov.ma/data/fr/dataset/situation-journaliere-des-barrages-dans-le-bassin-du-tensift): 5 dams, August to October 2026.

The original XLSX files are in `data/raw/` and the consolidated CSV files in `data/processed/`.

## Pipeline

1. **Preparation** (`src/data_preparation.py`): converts the XLSX files into consolidated CSV files.
2. **Spark SQL** (`src/spark_sql_processing.py`): cleaning, yearly, monthly and seasonal aggregations, dam statistics, rolling features (7-day and 30-day totals and averages).
3. **Spark MLlib** (`src/spark_ml.py`): regression of the day's rainfall, classification of rainy or dry days (Random Forest), clustering of monthly profiles (K-Means).
4. **Structured Streaming** (`src/spark_streaming.py`): simulates a stream of readings and aggregates it continuously with a checkpoint.
5. **Streamlit app** (`app.py`): exploration, dams, streaming, model results and a decision-support page.

A Databricks version of the pipeline is in `notebooks/databricks_pipeline.py`, and a notebook version in `notebooks/pipeline_complet.ipynb`.

## Machine learning results

| Model | Result |
|---|---|
| K-Means clustering (k = 4) | silhouette 0.74 |
| Random Forest classification | accuracy 93.8%, weighted F1 92.6% |
| Regression of the day's rainfall | R² 0.21, MAE 0.45 mm |

The classification accuracy should be read with caution: 93% of days are dry. Of the 107 rainy days in the test set, the model detects 30 (28% recall on this class, 70% precision). Predicting a day's rainfall from past readings alone remains difficult, as the modest R² of the regression confirms.

![Classification results](docs/screenshots/ml_classif.png)

## Running the project

Requirements: Python 3.11, Java 8, 11 or 17 (for Spark).

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt

python src/data_preparation.py
python src/spark_sql_processing.py
python src/spark_ml.py
python src/spark_streaming.py   # optional: stream simulation

streamlit run app.py
```

Precomputed results are provided in `data/processed/spark_results/` and the models in `models/`, so the app can be started directly with `streamlit run app.py`.

## Screenshots

| Exploration | Dams | Decision support |
|---|---|---|
| ![](docs/screenshots/exploration.png) | ![](docs/screenshots/barrages.png) | ![](docs/screenshots/decision.png) |

## Technologies

PySpark, Spark SQL, Spark MLlib, Structured Streaming, Databricks, pandas, Streamlit, Plotly.
