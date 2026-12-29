import json
from contextlib import asynccontextmanager
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = "artifacts/xgb_fraud.ubj"
META_PATH = "artifacts/metadata.json"

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    with open(META_PATH, "r") as f:
        meta = json.load(f)

    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)

    state["model"] = model
    state["feature_names"] = meta["feature_names"]
    state["cat_cols"] = meta["cat_cols"]
    state["cat_categories"] = meta["cat_categories"]
    state["threshold"] = meta["threshold"]
    state["metrics"] = meta["metrics"]

    yield

    state.clear()


app = FastAPI(title="Fraud Detection API", lifespan=lifespan)


class TransactionRequest(BaseModel):
    data: dict[str, Any]


def prepare_features(raw_data: dict[str, Any]) -> pd.DataFrame:
    df = pd.DataFrame([raw_data])

    eng_cols = [
        "hour",
        "day_of_week",
        "TransactionAmt_log",
        "TransactionAmt_decimal",
        "null_count",
    ]
    raw_cols = [c for c in state["feature_names"] if c not in eng_cols] + ["TransactionDT"]
    df = df.reindex(columns=raw_cols)

    df["null_count"] = df[raw_cols].isnull().sum(axis=1)

    dt = pd.to_numeric(df["TransactionDT"], errors="coerce")
    amt = pd.to_numeric(df["TransactionAmt"], errors="coerce")

    df["hour"] = (dt // 3600) % 24
    df["day_of_week"] = (dt // (3600 * 24)) % 7
    df["TransactionAmt_log"] = np.log1p(amt)
    df["TransactionAmt_decimal"] = amt - np.floor(amt)

    for col in state["cat_cols"]:
        allowed = state["cat_categories"][col]
        vals = df[col].fillna("nan").astype(str)
        vals = vals.where(vals.isin(allowed))
        df[col] = pd.Categorical(vals, categories=allowed)

    num_cols = [c for c in state["feature_names"] if c not in state["cat_cols"]]
    df[num_cols] = df[num_cols].apply(pd.to_numeric, errors="coerce")

    return df[state["feature_names"]]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "threshold": state["threshold"],
        "metrics": state["metrics"],
    }


@app.post("/predict")
def predict(request: TransactionRequest):
    X = prepare_features(request.data)
    prob = float(state["model"].predict_proba(X)[0, 1])
    is_fraud = prob >= state["threshold"]

    return {
        "fraud_probability": round(prob, 4),
        "threshold": round(state["threshold"], 4),
        "is_fraud": is_fraud,
        "decision": "FLAG" if is_fraud else "APPROVE",
    }