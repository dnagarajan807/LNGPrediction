# LNG Feed-Gas Forecasting - Sample Repo

This repository contains code and a synthetic dataset for an LNG operator use-case: forecasting feed gas availability using well performance, pipeline health, maintenance schedules, and weather.

## Contents
- `data/` - synthetic CSV files (wells, pipeline, weather, merged target)
- `src/` - example training, inference and utility scripts (XGBoost + LSTM)
- `notebooks/` - sample EDA & training notebooks (skeletons)
- `scripts/` - helper scripts to generate data and run training
- `requirements.txt` - Python dependencies

## How to use

1. Create a Python environment and install dependencies:
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. Generate (or inspect) synthetic data (already present in `data/`):
```bash
python scripts/generate_synthetic_data.py --out_dir data/
```

3. Train the XGBoost model:
```bash
python src/models/train_xgboost.py --data_path data/merged_feed_gas.csv --output_dir models/
```

4. Train the LSTM model (for pipeline flow time-series forecasting):
```bash
python src/models/train_lstm.py --data_path data/pipeline_timeseries.csv --output_dir models/
```

5. Run inference and evaluate:
```bash
python src/inference.py --models_dir models/ --data data/merged_feed_gas.csv
```

This repo is a starting point and contains clear TODOs where you should plug in real connectors (Azure Data Factory / SAP extractors) and productionize (CI/CD, monitoring, infra).