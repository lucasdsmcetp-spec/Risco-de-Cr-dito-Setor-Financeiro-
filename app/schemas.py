"""Contrato de entrada e saída da API (Pydantic)."""
from typing import Literal, Optional
from pydantic import BaseModel, Field


class LoanInput(BaseModel):
    person_age: int = Field(..., ge=18, le=100, description="Idade do cliente")
    person_income: float = Field(..., gt=0, description="Renda anual")
    person_home_ownership: Literal["RENT", "OWN", "MORTGAGE", "OTHER"]
    person_emp_length: Optional[float] = Field(None, ge=0, le=60, description="Anos de emprego")
    loan_intent: Literal["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"]
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"]
    loan_amnt: float = Field(..., gt=0, description="Valor do empréstimo")
    loan_int_rate: Optional[float] = Field(None, ge=0, le=100, description="Taxa de juros (%)")
    cb_person_default_on_file: Literal["Y", "N"]
    cb_person_cred_hist_length: int = Field(..., ge=0, le=80, description="Anos de histórico de crédito")

    model_config = {
        "json_schema_extra": {
            "example": {
                "person_age": 30, "person_income": 55000, "person_home_ownership": "RENT",
                "person_emp_length": 4, "loan_intent": "PERSONAL", "loan_grade": "C",
                "loan_amnt": 12000, "loan_int_rate": 13.5,
                "cb_person_default_on_file": "N", "cb_person_cred_hist_length": 5,
            }
        }
    }


class PredictionOutput(BaseModel):
    probabilidade_inadimplencia: float
    threshold_utilizado: float
    classificacao_risco: Literal["Baixo", "Médio", "Alto"]
    acao_recomendada: str
