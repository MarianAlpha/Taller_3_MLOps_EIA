import pandas as pd
import numpy as np
import joblib
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, FunctionTransformer
from pandas import DataFrame
from pydantic import BaseModel, ValidationError
from fastapi import FastAPI, HTTPException

_data  = joblib.load("prepared_data.pkl")
_best  = joblib.load("best_model.pkl")

_model         = _best['best_model']
_scaler        = _data['scaler']
_winsor_limits = _data['winsor_limits']

COLUMNS = _data['selected_features']

def _winsorize(X):
    df = pd.DataFrame(X, columns=COLUMNS)
    for col, (p1, p99) in _winsor_limits.items():
        if col in df.columns:
            df[col] = df[col].clip(lower=p1, upper=p99)
    return df.values

pipeline = Pipeline([
    ('winsor', FunctionTransformer(_winsorize)),
    ('scaler', _scaler),
    ('model',  _model)
])

# ── FastAPI ───────────────────────────────────────────────────────────────────
app = FastAPI()

class DataPredict(BaseModel):
    data_to_predict: list[list] = [
        [0.82, 0.88, 0.05, 0.79, 0.09, 0.79, 0.06, 0.05, 0.10, 0.14, 1.20, 0.10],
        [0.41, 0.72, 0.01, 0.52, 0.22, 0.64, 0.01, 0.25, 0.56, 0.95, 0.30, 0.88],
    ]

@app.post("/predict")
def predict(request: DataPredict):
    try:
        df_data    = DataFrame(request.data_to_predict, columns=COLUMNS)
        prediction = pipeline.predict(df_data)
        probability = pipeline.predict_proba(df_data)[:, 1]
        results = [
            {"bankrupt": int(pred), "probability": round(float(prob), 4)}
            for pred, prob in zip(prediction, probability)
        ]
        return {"predictions": results}
    except ValidationError as ve:
        raise HTTPException(status_code=400, detail=ve.errors())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def home():
    return {"Universidad EIA": "MLOps - Bankruptcy Prediction"}