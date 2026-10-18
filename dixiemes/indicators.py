"""Indicateurs techniques causaux et alignement sans biais d'anticipation.

Convention : les séries sont indexées par l'heure d'OUVERTURE de la bougie.
Une valeur calculée sur la bougie ouverte à T n'est connue qu'à T + durée.
`align()` décale donc chaque série de sa durée avant de la projeter sur la
grille de simulation : une bougie de simulation ouverte à t ne voit que des
bougies clôturées au plus tard à t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import TF_DELTA

OHLC_AGG = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}


def resample(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Agrège en bougies plus longues (étiquette = heure d'ouverture, UTC)."""
    rule = {"4h": "4h", "1d": "1D", "1h": "1h", "1w": "W-MON"}[tf]
    out = df[list(OHLC_AGG)].resample(rule, label="left", closed="left").agg(OHLC_AGG)
    # On retire la dernière bougie si elle est incomplète.
    last_needed = out.index[-1] + TF_DELTA[tf]
    if df.index[-1] + (df.index[1] - df.index[0]) < last_needed:
        out = out.iloc[:-1]
    return out.dropna()


def true_range(df: pd.DataFrame) -> pd.Series:
    pc = df["close"].shift(1)
    return pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()],
                     axis=1).max(axis=1)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    """ATR de Wilder."""
    return true_range(df).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def sma(s: pd.Series, n: int) -> pd.Series:
    return s.rolling(n, min_periods=n).mean()


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100.0).where(up.notna())


def bollinger_lower(s: pd.Series, n: int = 20, k: float = 2.0) -> pd.Series:
    return s.rolling(n, min_periods=n).mean() - k * s.rolling(n, min_periods=n).std(ddof=0)


def bollinger_upper(s: pd.Series, n: int = 20, k: float = 2.0) -> pd.Series:
    return s.rolling(n, min_periods=n).mean() + k * s.rolling(n, min_periods=n).std(ddof=0)


def align(series: pd.Series, src_tf: str, base_index: pd.DatetimeIndex) -> np.ndarray:
    """Projette une série calculée en `src_tf` sur la grille de simulation.

    La valeur de la bougie ouverte à T est disponible à T + durée(src_tf).
    """
    s = series.copy()
    s.index = s.index + TF_DELTA[src_tf]
    s = s[~s.index.duplicated(keep="last")]
    return s.reindex(base_index, method="ffill").to_numpy(dtype=float)
