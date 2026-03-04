from __future__ import annotations
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from ..data.features import ema, atr, rsi

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"]
    e20 = ema(c, 20)
    e50 = ema(c, 50)
    a14 = atr(df, 14)
    r14 = rsi(c, 14)

    # features simples
    out = pd.DataFrame(index=df.index)
    out["ret1"] = c.pct_change()
    out["ema_diff"] = (e20 - e50) / c
    out["atr_pct"] = a14 / c
    out["rsi"] = r14 / 100.0
    out["vol_norm"] = (df["volume"] / df["volume"].rolling(50).mean())
    return out.dropna()

def make_labels(df: pd.DataFrame, horizon: int = 12, thr: float = 0.002) -> pd.Series:
    """
    Label "trend" si mouvement directionnel net sur horizon.
    Très simple: abs(return_h) > thr => trend, sinon range.
    """
    c = df["close"]
    rh = c.pct_change(horizon).shift(-horizon)
    y = (rh.abs() > thr).astype(int)  # 1=trend, 0=range
    return y

class RegimeModel:
    def __init__(self, model_path: str):
        self.model_path = model_path
        self.model: RandomForestClassifier | None = None

    def load(self) -> bool:
        if os.path.exists(self.model_path):
            self.model = joblib.load(self.model_path)
            return True
        return False

    def train(self, df: pd.DataFrame):
        X = build_features(df)
        y = make_labels(df).reindex(X.index).dropna()
        X = X.loc[y.index]

        # garde uniquement lignes valides
        if len(X) < 200:
            raise ValueError("Not enough samples to train regime model")

        m = RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            random_state=42,
            class_weight="balanced"
        )
        m.fit(X.values, y.values)
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        joblib.dump(m, self.model_path)
        self.model = m

    def predict_regime(self, df: pd.DataFrame) -> str:
        if self.model is None:
            raise ValueError("Model not loaded")
        X = build_features(df)
        if len(X) == 0:
            return "unknown"
        x = X.iloc[-1].values.reshape(1, -1)
        pred = int(self.model.predict(x)[0])
        return "trend" if pred == 1 else "range"
