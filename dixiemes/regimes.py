"""Régimes de marché haussier / baissier.

Trois familles de définitions :
- « macro » : calendrier des cycles du marché crypto daté a posteriori sur BTC
  (config `regimes.macro_bull_periods`), éventuellement avec des retards
  d'activation / de coupure pour simuler un jugement humain tardif ;
- « zigzag » : jambes haussières creux -> pic de l'actif lui-même, avec un seuil
  de retournement (a posteriori, borne supérieure irréaliste : par construction,
  aucune baisse > seuil à l'intérieur d'une jambe haussière) ;
- « indicateur » : signal calculé en temps réel sur des bougies clôturées
  (SMA 200 j, golden cross, EMA 21 semaines, SMA 50 semaines, momentum 12 mois),
  sur BTC (régime de marché) ou sur l'actif lui-même.

Toutes les fonctions renvoient une série journalière booléenne (True = haussier)
indexée par date d'ouverture du jour UTC ; `to_mask()` la projette sur la grille
horaire de simulation sans biais d'anticipation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import indicators as ind


# --------------------------------------------------------------------------- #
# Datation
# --------------------------------------------------------------------------- #
def zigzag(close: pd.Series, threshold: float) -> list[tuple[str, pd.Timestamp, float]]:
    """Pivots (« peak » / « trough ») confirmés par un retournement >= threshold."""
    pivots = []
    trend = 0
    hi = lo = float(close.iloc[0])
    hi_t = lo_t = close.index[0]
    for t, p in close.items():
        if trend >= 0 and p > hi:
            hi, hi_t = p, t
        if trend <= 0 and p < lo:
            lo, lo_t = p, t
        if trend >= 0 and p <= hi * (1 - threshold):
            pivots.append(("peak", hi_t, hi))
            trend, lo, lo_t = -1, p, t
        elif trend <= 0 and p >= lo * (1 + threshold):
            pivots.append(("trough", lo_t, lo))
            trend, hi, hi_t = 1, p, t
    return pivots


def periods_to_daily(periods, index: pd.DatetimeIndex) -> pd.Series:
    s = pd.Series(False, index=index)
    for a, b in periods:
        s.loc[(index >= a) & (index < b)] = True
    return s


def zigzag_bull_periods(close: pd.Series, threshold: float) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    piv = zigzag(close, threshold)
    out, start = [], None
    if piv and piv[0][0] == "peak":
        start = close.index[0]
    for kind, t, _ in piv:
        if kind == "trough":
            start = t
        elif kind == "peak" and start is not None:
            out.append((start, t))
            start = None
    if start is not None:
        out.append((start, close.index[-1] + pd.Timedelta("1D")))
    return out


def macro_bull_periods(cfg: dict, delay_in_days: int = 0, delay_out_days: int = 0):
    out = []
    for a, b in cfg["regimes"]["macro_bull_periods"]:
        s = pd.Timestamp(a, tz="UTC") + pd.Timedelta(days=delay_in_days)
        e = (pd.Timestamp(b, tz="UTC") if b else pd.Timestamp.now(tz="UTC")) + pd.Timedelta(days=delay_out_days)
        out.append((s, e))
    return out


# --------------------------------------------------------------------------- #
# Indicateurs temps réel (valeur au jour d = calculée sur la clôture du jour d)
# --------------------------------------------------------------------------- #
def _confirm(raw: pd.Series, n: int) -> pd.Series:
    """Hystérésis : on ne change d'état qu'après n clôtures consécutives du nouvel état."""
    if n <= 1:
        return raw
    vals = raw.to_numpy()
    out = np.full(len(vals), np.nan)
    state = np.nan
    run = 0
    last = np.nan
    for i, v in enumerate(vals):
        if np.isnan(v):
            continue
        run = run + 1 if v == last else 1
        last = v
        if np.isnan(state):
            state = v
        elif v != state and run >= n:
            state = v
        out[i] = state
    return pd.Series(out, index=raw.index)


def indicator_daily(d1: pd.DataFrame, spec: dict) -> pd.Series:
    """Série journalière 1.0 (haussier) / 0.0 (baissier) / NaN (amorçage)."""
    t = spec["type"]
    c = d1["close"]
    if t == "sma":
        m = ind.sma(c, spec.get("n", 200))
        raw = (c > m).astype(float).where(m.notna())
    elif t == "cross":
        f, s = ind.sma(c, spec.get("fast", 50)), ind.sma(c, spec.get("slow", 200))
        raw = (f > s).astype(float).where(s.notna())
    elif t in ("ema_w", "sma_w"):
        w = ind.resample(d1, "1w")
        m = ind.ema(w["close"], spec["n"]) if t == "ema_w" else ind.sma(w["close"], spec["n"])
        wk = (w["close"] > m).astype(float).where(m.notna())
        # valeur hebdomadaire connue à la clôture de la semaine -> projetée sur les jours suivants
        daily_idx = d1.index
        raw = pd.Series(ind.align(wk, "1w", daily_idx + pd.Timedelta("1D")), index=daily_idx)
    elif t == "momentum":
        n = spec.get("days", 365)
        raw = (c > c.shift(n)).astype(float).where(c.shift(n).notna())
    else:
        raise ValueError(f"Indicateur de régime inconnu : {t}")
    return _confirm(raw, spec.get("confirm", 1))


def to_mask(daily: pd.Series, index: pd.DatetimeIndex, causal: bool = True) -> np.ndarray:
    """Projette un régime journalier sur la grille horaire.

    causal=True (indicateurs) : l'état calculé à la clôture du jour d s'applique
    à partir du jour d+1. causal=False (calendriers a posteriori) : l'état du
    jour d s'applique au jour d lui-même.
    """
    s = daily.astype(float)
    if causal:
        v = ind.align(s, "1d", index)
    else:
        v = s.reindex(index.floor("1D")).to_numpy(dtype=float)
    return np.nan_to_num(v, nan=0.0) > 0.5


def daily_periods(daily: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Périodes contiguës où daily == 1."""
    d = daily.fillna(0.0) > 0.5
    out, start = [], None
    for t, v in d.items():
        if v and start is None:
            start = t
        elif not v and start is not None:
            out.append((start, t))
            start = None
    if start is not None:
        out.append((start, d.index[-1] + pd.Timedelta("1D")))
    return out


# --------------------------------------------------------------------------- #
# Évaluation d'un indicateur face au calendrier macro
# --------------------------------------------------------------------------- #
def evaluate_indicator(sig: pd.Series, d1: pd.DataFrame, macro: list, name: str, asset: str) -> dict:
    """Retards aux retournements macro, chute subie avant la coupure, faux signaux."""
    sig = sig.dropna()
    close = d1["close"].reindex(sig.index)
    truth = periods_to_daily(macro, sig.index)
    ok = (sig > 0.5) == truth
    switches = int((sig.diff().abs() > 0).sum())
    years = len(sig) / 365.25
    exit_lags, exit_drops, worst_before_exit, entry_lags, entry_gains = [], [], [], [], []
    for a, b in macro:
        # coupure : première date >= pic où le signal est baissier
        if sig.index[0] <= b <= sig.index[-1]:
            after = sig.loc[b:]
            bear = after[after < 0.5]
            if len(bear):
                te = bear.index[0]
                exit_lags.append((te - b).days)
                pk = d1["close"].loc[:b].iloc[-30:].max()
                exit_drops.append(float(d1["close"].loc[te] / pk - 1))
                worst_before_exit.append(float(d1["low"].loc[b:te].min() / pk - 1))
        # activation : première date >= creux où le signal est haussier
        if sig.index[0] <= a <= sig.index[-1]:
            after = sig.loc[a:]
            bull = after[after > 0.5]
            if len(bull):
                ts = bull.index[0]
                entry_lags.append((ts - a).days)
                entry_gains.append(float(d1["close"].loc[ts] / d1["close"].loc[a:].iloc[0] - 1))
    # pire chute du prix (depuis le plus haut) PENDANT les périodes déclarées haussières
    worst_in_bull = 0.0
    for a, b in daily_periods(sig):
        seg = d1.loc[a:b - pd.Timedelta("1D")]
        if len(seg) > 1:
            worst_in_bull = min(worst_in_bull, float((seg["low"] / seg["high"].cummax() - 1).min()))
    return {"indicator": name, "asset": asset, "agreement": float(ok.mean()), "switches_per_year": switches / years,
            "bull_share": float((sig > 0.5).mean()),
            "exit_lag_days": np.mean(exit_lags) if exit_lags else np.nan,
            "drop_at_exit": np.mean(exit_drops) if exit_drops else np.nan,
            "worst_drop_before_exit": min(worst_before_exit) if worst_before_exit else np.nan,
            "entry_lag_days": np.mean(entry_lags) if entry_lags else np.nan,
            "gain_missed_at_entry": np.mean(entry_gains) if entry_gains else np.nan,
            "worst_drop_while_bull": worst_in_bull}
