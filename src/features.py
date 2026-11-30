"""Engenharia de atributos reutilizável (treino e API usam a MESMA função)."""
import numpy as np
import pandas as pd


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cria `comprometimento_renda = (loan_amnt / person_income) * 100`.

    - Renda <= 0 ou ausente vira NaN (evita divisão por zero / infinito).
    - Os NaN resultantes são imputados pela mediana DENTRO do Pipeline
      (ajustada só no treino), garantindo zero data leakage.
    """
    X = df.copy()
    income = pd.to_numeric(X["person_income"], errors="coerce")
    loan = pd.to_numeric(X["loan_amnt"], errors="coerce")
    safe_income = income.where(income > 0)  # renda <= 0 -> NaN
    ratio = (loan / safe_income) * 100
    X["comprometimento_renda"] = ratio.replace([np.inf, -np.inf], np.nan)
    return X
