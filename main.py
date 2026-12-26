from fastapi import FastAPI
import joblib
import pandas as pd
from pathlib import Path

app = FastAPI()
model = joblib.load(Path(__file__).resolve().parent / "model.joblib")

@app.get("/predict")
def predict(distance: float, pickup: int, dropoff: int, hour: int):
    row = pd.DataFrame([{"trip_distance": distance, "PULocationID": pickup,
                         "DOLocationID": dropoff, "pickup_hour": hour}])
    return {"minutes": round(float(model.predict(row)[0]), 1)}
