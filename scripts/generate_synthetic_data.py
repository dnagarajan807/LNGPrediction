# Synthetic data generator for LNG feed gas forecasting sample repo.
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

def make_synthetic_data(start_date="2024-01-01", days=365, wells=5):
    dates = pd.date_range(start=start_date, periods=days, freq="D")
    # wells table (static attributes)
    wells_meta = []
    for i in range(wells):
        wells_meta.append({
            "well_id": f"W{i+1:02d}",
            "well_type": np.random.choice(["onshore","offshore"]),
            "design_capacity": int(np.random.uniform(500, 2500)),
            "installation_year": np.random.randint(1990, 2020)
        })
    wells_meta = pd.DataFrame(wells_meta)

    # well daily production
    wp = []
    for w in wells_meta['well_id']:
        base = np.random.uniform(0.5, 1.0)
        for d in dates:
            seasonal = 1.0 + 0.05*np.sin(2*np.pi*(d.timetuple().tm_yday)/365)
            maintenance = 1.0
            if np.random.rand() < 0.02:
                maintenance = 0.2  # spike maintenance day
            pressure = np.random.normal(50, 5)
            flow = max(0, base * wells_meta.loc[wells_meta.well_id==w, 'design_capacity'].values[0] * seasonal * (pressure/50) * maintenance + np.random.normal(0,50))
            wp.append({"date": d, "well_id": w, "pressure": pressure, "well_flow": flow, "maintenance_flag": 1 if maintenance<1 else 0})
    well_prod = pd.DataFrame(wp)

    # pipeline timeseries (aggregated)
    pipeline = []
    flow_baseline = 3000
    for d in dates:
        maint = 1 if np.random.rand() < 0.01 else 0
        pressure = np.random.normal(60,6)
        temp = 15 + 10*np.sin(2*np.pi*(d.timetuple().tm_yday)/365)
        storms = 1 if np.random.rand() < 0.03 else 0
        flow = max(0, flow_baseline + np.random.normal(0,200) - 300*maint - 200*storms + pressure)
        pipeline.append({"date": d, "pipeline_pressure": pressure, "pipeline_flow": flow, "pipeline_maintenance": maint, "storm": storms, "temp": temp})
    pipeline = pd.DataFrame(pipeline)

    # weather (region-level)
    weather = []
    for d in dates:
        temp = 15 + 10*np.sin(2*np.pi*(d.timetuple().tm_yday)/365) + np.random.normal(0,2)
        wind = np.random.normal(5,1.5)
        precip = max(0, np.random.exponential(0.5) - 0.2)
        storm = 1 if np.random.rand() < 0.03 else 0
        weather.append({"date": d, "temperature": temp, "wind_speed": wind, "precip_mm": precip, "storm": storm})
    weather = pd.DataFrame(weather)

    # aggregate to create feed_gas target (sum of well flows minus pipeline losses + random shortage events)
    merged = pipeline[['date','pipeline_flow','pipeline_maintenance','storm','temp']].copy()
    daily_well = well_prod.groupby("date").well_flow.sum().reset_index().rename(columns={"well_flow":"total_well_flow"})
    merged = merged.merge(daily_well, on='date', how='left')
    # create shortfall events
    for i,row in merged.iterrows():
        shortage_event = 1 if np.random.rand() < 0.02 else 0
        feed_available = row.total_well_flow * 0.98 - (row.pipeline_maintenance*300) - (row.storm*500) - (shortage_event*1000) + np.random.normal(0,100)
        merged.at[i,'feed_gas_available'] = max(0, feed_available)
        merged.at[i,'shortage_event'] = shortage_event
    return wells_meta, well_prod, pipeline, weather, merged

if __name__ == '__main__':
    wells_meta, well_prod, pipeline, weather, merged = make_synthetic_data()
    wells_meta.to_csv("data/wells_meta.csv", index=False)
    well_prod.to_csv("data/well_daily.csv", index=False)
    pipeline.to_csv("data/pipeline_timeseries.csv", index=False)
    weather.to_csv("data/weather.csv", index=False)
    merged.to_csv("data/merged_feed_gas.csv", index=False)
    print("Wrote synthetic CSVs to data/")