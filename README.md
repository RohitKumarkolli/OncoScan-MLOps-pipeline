# ML Airflow Pipeline + Flask UI
## Complete Docker-based ML Pipeline with Web Interface

---

## 📁 Project Structure

```
ml_airflow_project/
├── dags/
│   └── ml_pipeline_dag.py       ← Airflow DAG (5 tasks)
├── src/
│   ├── __init__.py
│   ├── data_ingestion.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   └── evaluate.py
├── flask_app/
│   ├── app.py                   ← Flask web server
│   ├── templates/index.html     ← UI (dark medical theme)
│   └── Dockerfile
├── models/                      ← model.pkl saved here by pipeline
├── data/raw/                    ← raw CSV
├── data/processed/              ← scaled CSVs + scaler.pkl
├── mlruns/                      ← MLflow artifacts
├── Dockerfile                   ← Airflow custom image
├── docker-compose.yml           ← All 5 services
├── requirements.txt             ← Airflow dependencies
└── flask_requirements.txt       ← Flask dependencies
```

---

## 🚀 Step-by-Step Execution Guide

### Prerequisites
- Docker Desktop installed and running
- Docker Compose v2+ (`docker compose version`)
- Ports 5000, 5001, 8080 must be free

---

### Step 1 — Set Environment (Linux/Mac only)
```bash
echo "AIRFLOW_UID=$(id -u)" >> .env
```
> Windows users: skip this step, the default value in .env works fine.

---

### Step 2 — Build Docker Images
```bash
docker compose build --no-cache
```
⏳ Takes 5–10 minutes on first run (downloading base images + installing packages).

---

### Step 3 — Initialize Airflow Database
```bash
docker compose up airflow-init
```
✅ Wait until you see: `Airflow initialized successfully!`
Then press **Ctrl+C**.

---

### Step 4 — Start All Services
```bash
docker compose up -d
```

Check all containers are healthy:
```bash
docker compose ps
```

Expected output:
```
NAME                        STATUS          PORTS
...airflow-webserver-1      Up (healthy)    0.0.0.0:8080->8080/tcp
...airflow-scheduler-1      Up
...postgres-1               Up (healthy)
...mlflow-1                 Up              0.0.0.0:5000->5000/tcp
...flask-ui-1               Up              0.0.0.0:5001->5001/tcp
```

---

### Step 5 — Run the ML Pipeline in Airflow
1. Open http://localhost:8080
2. Login: **admin** / **admin**
3. Find the `ml_pipeline` DAG
4. Toggle it ON (blue switch)
5. Click ▶ **Trigger DAG**
6. Watch all 5 tasks turn green (~5 minutes)

Tasks in order:
- ✅ data_ingestion
- ✅ data_preprocessing
- ✅ feature_engineering
- ✅ model_training
- ✅ model_evaluation

---

### Step 6 — Open the Flask UI
1. Open http://localhost:5001
2. The model is now loaded automatically
3. Use the sliders to set feature values
4. Click **Run Prediction** to see results

---

### Step 7 — View MLflow Experiments
Open http://localhost:5000 to see:
- All training runs with parameters
- Accuracy, F1, ROC-AUC metrics
- Feature importance artifacts
- Saved model artifacts

---

## 🛑 Stopping the Project
```bash
# Stop all containers (keeps data)
docker compose down

# Full reset including volumes
docker compose down -v
```

---

## 🐛 Troubleshooting

| Problem | Fix |
|---|---|
| DAG not showing in UI | Wait 30s, check: `docker compose logs airflow-scheduler` |
| Flask UI shows "Model Offline" | Run the Airflow pipeline first, then refresh |
| Port already in use | Stop other services using ports 5000/5001/8080 |
| ModuleNotFoundError in tasks | Check PYTHONPATH in docker-compose.yml is `/opt/airflow` |
| Container keeps restarting | Run `docker compose logs <service-name>` to see error |
| Permission errors on Linux | Run `sudo chown -R $(id -u) logs/ data/ models/ mlruns/` |

---

## 🔗 Service URLs

| Service | URL | Credentials |
|---|---|---|
| Flask UI (Model Testing) | http://localhost:5001 | None |
| Airflow UI | http://localhost:8080 | admin / admin |
| MLflow UI | http://localhost:5000 | None |

---

## 📝 After Code Changes

| Change | Action needed |
|---|---|
| Edit `src/*.py` or `dags/*.py` | Just re-trigger DAG (volumes are live) |
| Edit `flask_app/app.py` or `index.html` | `docker compose restart flask-ui` |
| Edit `requirements.txt` or `Dockerfile` | `docker compose build && docker compose up -d` |
