# House Price Prediction MLOps
Prediksi harga rumah, dataset [Kaggle House Prices](https://www.kaggle.com/c/house-prices-advanced-regression-techniques).

Metrik: MAE, RMSE, R2. Batas quality gate MAE 25.000 USD (baseline tebak rata-rata sekitar 59.600).

## Cara menjalankan
Butuh Python 3.11+, Git, dan Docker Desktop. Taruh `train.csv` dari Kaggle di folder `data/`.

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt pytest==9.2.0
docker compose up -d --build
python -m src.models.trainer
```
Lalu jalankan POST /admin/reload di http://localhost:8000/docs.

## Arsitektur
api -> mlflow, prometheus -> api, grafana -> prometheus

Port: api 8000, mlflow 5001, prometheus 9090, grafana 3000

## Screenshot
![Training](screenshots/training.jpeg)
![MLflow runs](screenshots/mlflow_runs.jpeg)
![MLflow registry](screenshots/mlflow_registry.jpeg)
![Promote rollback](screenshots/promote_rollback.jpeg)
![Log](screenshots/logs.jpeg)
![Grafana](screenshots/grafana.jpeg)
![Drift](screenshots/drift.jpeg)

## Drift
Data normal = test set. Data drift = rumah di test set yang dibangun tahun 2000 ke atas.
Data normal tidak drift. Pada rumah baru, YearBuilt, kualitas, garasi, dan luas bergeser,
jadi error model di segmen ini perlu dipantau dan dilatih ulang kalau memburuk.

## Kalau produksi
Auth untuk /admin/reload, alert, jadwal retraining, dan versioning data.