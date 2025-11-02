#!/usr/bin/env python3
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import xgboost as xgb
import joblib
import os

def train(data_path, output_dir):
    df = pd.read_csv(data_path, parse_dates=["date"])
    df = df.sort_values("date")
    # simple feature engineering
    df['dayofyear'] = df['date'].dt.dayofyear
    df['is_weekend'] = df['date'].dt.weekday >=5
    features = ['pipeline_flow','pipeline_pressure','temp','total_well_flow','dayofyear','is_weekend','pipeline_maintenance','storm']
    df = df.dropna(subset=features+['feed_gas_available'])
    X = df[features]
    y = df['feed_gas_available']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    dtrain = xgb.DMatrix(X_train, label=y_train)
    dtest = xgb.DMatrix(X_test, label=y_test)
    params = {'objective':'reg:squarederror','verbosity':1}
    bst = xgb.train(params, dtrain, num_boost_round=200)
    preds = bst.predict(dtest)
    rmse = mean_squared_error(y_test, preds, squared=False)
    print("XGBoost test RMSE:", rmse)
    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(bst, os.path.join(output_dir,"xgboost_model.joblib"))
    X_test['pred'] = preds
    X_test['actual'] = y_test.values
    X_test.to_csv(os.path.join(output_dir,"xgboost_test_predictions.csv"), index=False)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--output_dir", default="models/")
    args = parser.parse_args()
    train(args.data_path, args.output_dir)