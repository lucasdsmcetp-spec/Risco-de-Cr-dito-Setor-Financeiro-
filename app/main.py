"""API REST (FastAPI) para scoring de risco de crédito.
Rodar: uvicorn app.main:app --reload   |   Docs: http://127.0.0.1:8000/docs
"""
import sys
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # permite o joblib encontrar src.features

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from app.schemas import LoanInput, PredictionOutput

MODEL_PATH = ROOT / "models" / "modelo_credito.joblib"
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    artefato = joblib.load(MODEL_PATH)  # carrega 1x na inicialização
    state["pipeline"] = artefato["pipeline"]
    state["threshold"] = artefato["threshold"]
    state["modelo"] = artefato.get("nome_modelo", "desconhecido")
    yield
    state.clear()


app = FastAPI(title="API de Risco de Crédito", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "modelo": state.get("modelo"), "threshold": state.get("threshold")}


@app.post("/predict", response_model=PredictionOutput)
def predict(payload: LoanInput):
    try:
        df = pd.DataFrame([payload.model_dump()])
        proba = float(state["pipeline"].predict_proba(df)[0, 1])
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Erro na predição: {e}")

    t = state["threshold"]
    if proba >= t:
        risco, acao = "Alto", "Negar ou encaminhar para análise manual / exigir garantias"
    elif proba >= t * 0.5:
        risco, acao = "Médio", "Aprovar com limite reduzido ou taxa ajustada ao risco"
    else:
        risco, acao = "Baixo", "Aprovar crédito"
    return PredictionOutput(
        probabilidade_inadimplencia=round(proba, 4),
        threshold_utilizado=round(t, 4),
        classificacao_risco=risco,
        acao_recomendada=acao,
    )
