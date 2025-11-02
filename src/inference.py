#!/usr/bin/env python3
import argparse, joblib, os
import pandas as pd
from tensorflow.keras.models import load_model
import numpy as np

def run_inference(models_dir, data_path):
    df = pd.read_csv(data_path, parse_dates=['date']).sort_values('date')
    # simple xgboost inference
    xgb_model_path = os.path.join(models_dir,'xgboost_model.joblib')
    if os.path.exists(xgb_model_path):
        bst = joblib.load(xgb_model_path)
        df['dayofyear'] = df['date'].dt.dayofyear
        df['is_weekend'] = df['date'].dt.weekday >=5
        features = ['pipeline_flow','pipeline_pressure','temp','total_well_flow','dayofyear','is_weekend','pipeline_maintenance','storm']
        X = df[features].fillna(0)
        import xgboost as xgb
        preds = bst.predict(xgb.DMatrix(X))
        df['xgb_pred'] = preds
    # LSTM inference skipped here (would need sequence building)
    out = os.path.join(models_dir, 'inference_output.csv')
    df.to_csv(out, index=False)
    print("Inference written to", out)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--models_dir", required=True)
    parser.add_argument("--data", required=True)
    args = parser.parse_args()
    run_inference(args.models_dir, args.data)