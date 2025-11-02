#!/usr/bin/env python3
import argparse
import pandas as pd
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.preprocessing import MinMaxScaler
import os

def make_sequences(df, seq_len=14):
    X, y = [], []
    for i in range(len(df)-seq_len):
        X.append(df[['pipeline_flow','pipeline_pressure','temp']].iloc[i:i+seq_len].values)
        y.append(df['pipeline_flow'].iloc[i+seq_len])
    return np.array(X), np.array(y)

def train(data_path, output_dir):
    df = pd.read_csv(data_path, parse_dates=["date"]).sort_values("date")
    df = df[['date','pipeline_flow','pipeline_pressure','temp']].dropna().reset_index(drop=True)
    scaler = MinMaxScaler()
    df[['pipeline_flow','pipeline_pressure','temp']] = scaler.fit_transform(df[['pipeline_flow','pipeline_pressure','temp']])
    seq_len = 14
    X, y = make_sequences(df, seq_len=seq_len)
    split = int(len(X)*0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    model = Sequential([
        LSTM(64, input_shape=(seq_len, X.shape[2])),
        Dropout(0.2),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse')
    model.fit(X_train, y_train, epochs=10, batch_size=16, validation_data=(X_test, y_test))
    os.makedirs(output_dir, exist_ok=True)
    model.save(os.path.join(output_dir, "lstm_pipeline.h5"))
    print("Saved LSTM model to", output_dir)

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", required=True)
    parser.add_argument("--output_dir", default="models/")
    args = parser.parse_args()
    train(args.data_path, args.output_dir)