"""Données de marché prêtes pour le moteur et déclencheurs D1–D7.

Chaque déclencheur produit un tableau `entry_level` aligné sur la grille de
simulation :
  - NaN   : pas d'entrée possible sur cette bougie ;
  - +inf  : signal sur clôture -> entrée au marché à l'OUVERTURE de la bougie ;
  - x     : ordre conditionnel au prix x, déclenché si le prix le traverse
            dans la bougie (ou à l'ouverture si elle est déjà en dessous).
Tous les niveaux sont calculés à partir de bougies clôturées (voir `align`).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import indicators as ind
from .data import PRE_START_HISTORY, TF_DELTA, WARMUP, funding_per_bar, load_klines


@dataclass
class MarketData:
    asset: str
    tf: str
    df: pd.DataFrame                 # bougies de simulation
    h1: pd.DataFrame                 # bougies 1h (indicateurs)
    d1: pd.DataFrame                 # bougies journalières
    funding: np.ndarray
    cache: dict = field(default_factory=dict)
    start: pd.Timestamp | None = None    # début de la simulation (None = 1re bougie + WARMUP)
    restricted: bool = False             # True si simulation.start est imposé dans la config

    def __post_init__(self):
        if self.start is None:
            self.start = self.df.index[0] + WARMUP

    @property
    def d1_sim(self) -> pd.DataFrame:
        """Bougies journalières de la période simulée (analyses descriptives)."""
        return self.d1.loc[self.start.floor("1D"):] if self.restricted else self.d1

    @property
    def index(self) -> pd.DatetimeIndex:
        return self.df.index

    @property
    def arrays(self):
        d = self.df
        return (d["open"].to_numpy(float), d["high"].to_numpy(float),
                d["low"].to_numpy(float), d["close"].to_numpy(float))

    # ---- indicateurs alignés (mis en cache) ---------------------------------
    def feat(self, name: str) -> np.ndarray:
        if name in self.cache:
            return self.cache[name]
        h1, d1, idx = self.h1, self.d1, self.index
        if name == "close_1h":
            v = ind.align(h1["close"], "1h", idx)
        elif name == "high24_1h":
            v = ind.align(h1["high"].rolling(24, min_periods=24).max(), "1h", idx)
        elif name == "low24_1h":
            v = ind.align(h1["low"].rolling(24, min_periods=24).min(), "1h", idx)
        elif name == "atr_1h":
            v = ind.align(ind.atr(h1, 14), "1h", idx)
        elif name == "atr_1d":
            v = ind.align(ind.atr(d1, 14), "1d", idx)
        elif name == "ema20_1h":
            v = ind.align(ind.ema(h1["close"], 20), "1h", idx)
        elif name == "sma200_ok_1d":
            ok = (d1["close"] > ind.sma(d1["close"], 200)).astype(float)
            ok[ind.sma(d1["close"], 200).isna()] = np.nan
            v = ind.align(ok, "1d", idx)
        else:
            raise KeyError(name)
        self.cache[name] = v
        return v

    def event(self, mask: pd.Series, src_tf: str) -> np.ndarray:
        """Événement sur clôture d'une bougie `src_tf` -> +inf sur la PREMIÈRE
        bougie de simulation qui s'ouvre après cette clôture, NaN ailleurs."""
        out = np.full(len(self.index), np.nan)
        times = mask[mask.fillna(False).astype(bool)].index + TF_DELTA[src_tf]
        pos = self.index.searchsorted(times, side="left")
        pos = pos[pos < len(self.index)]
        out[pos] = np.inf
        return out


def load_market(cfg: dict, asset: str, tf: str | None = None) -> MarketData:
    tf = tf or cfg["simulation"]["timeframe"]
    full = load_klines(cfg, asset, tf)
    h1 = full if tf == "1h" else load_klines(cfg, asset, "1h")
    d1 = ind.resample(h1, "1d")
    start = cfg["simulation"].get("start")
    if start:
        # Les indicateurs (h1, d1) gardent tout l'historique ; la grille de simulation
        # est raccourcie mais conserve PRE_START_HISTORY avant le départ.
        start = max(pd.Timestamp(start, tz="UTC"), full.index[0] + WARMUP)
        df = full.loc[start - PRE_START_HISTORY:]
    else:
        df = full
    fund = funding_per_bar(cfg, asset, df.index, tf)
    return MarketData(asset, tf, df, h1, d1, fund, start=start or None, restricted=bool(start))


def market_from_frame(asset: str, df: pd.DataFrame, funding: np.ndarray) -> MarketData:
    """MarketData à partir d'un DataFrame 1h quelconque (Monte Carlo, stress tests)."""
    d1 = ind.resample(df, "1d")
    return MarketData(asset, "1h", df, df, d1, funding)


# --------------------------------------------------------------------------- #
def trigger_key(spec: dict) -> str:
    t = spec["type"]
    if t in ("D1", "D7"):
        return f"{t}_{spec.get('ref', 'prev_close')}_{spec.get('drop', 0.02):g}"
    if t == "D3":
        return f"D3_{spec.get('tf', '1h')}"
    if t == "D4":
        return "D4"
    return f"{t}_k{spec['k']:g}"


def entry_levels(md: MarketData, spec: dict, side: int = 1) -> np.ndarray:
    """Niveaux d'entrée. side=+1 : long (baisses) ; side=−1 : short miroir (hausses).

    Miroirs short : D1 hausse de x % au-dessus de la clôture précédente (ou du plus
    bas 24 h) ; D2 plus bas 24 h + k × ATR ; D3 clôture au-dessus de la Bollinger
    haute ; D4 RSI qui repasse sous 70 ; D5 EMA20 + k × ATR ; D6 D1 + réentrée
    après TP à k × ATR au-dessus du prix de sortie ; D7 D1 filtré par clôture < SMA 200 j.
    """
    key = f"lvl_{'L' if side > 0 else 'S'}_" + trigger_key(spec)
    if key in md.cache:
        return md.cache[key]
    t = spec["type"]
    s = 1 if side > 0 else -1
    if t in ("D1", "D6", "D7"):
        if t == "D6":
            ref, drop = "prev_close", 0.02
        else:
            ref, drop = spec.get("ref", "prev_close"), spec.get("drop", 0.02)
        if ref == "prev_close":
            base = md.feat("close_1h")
        else:
            base = md.feat("high24_1h") if s > 0 else md.feat("low24_1h")
        lvl = base * (1.0 - s * drop)
        if t == "D7":
            ok = md.feat("sma200_ok_1d")
            lvl = np.where(ok == (1.0 if s > 0 else 0.0), lvl, np.nan)
    elif t == "D2":
        ext = md.feat("high24_1h") if s > 0 else md.feat("low24_1h")
        lvl = ext - s * spec["k"] * md.feat("atr_1h")
    elif t == "D3":
        tf = spec.get("tf", "1h")
        src = md.h1 if tf == "1h" else ind.resample(md.h1, tf)
        if s > 0:
            ev = src["close"] < ind.bollinger_lower(src["close"], 20, 2.0)
        else:
            ev = src["close"] > ind.bollinger_upper(src["close"], 20, 2.0)
        lvl = md.event(ev, tf)
    elif t == "D4":
        r = ind.rsi(md.h1["close"], 14)
        ev = (r > 30) & (r.shift(1) <= 30) if s > 0 else (r < 70) & (r.shift(1) >= 70)
        lvl = md.event(ev, "1h")
    elif t == "D5":
        lvl = md.feat("ema20_1h") - s * spec["k"] * md.feat("atr_1h")
    else:
        raise ValueError(f"Déclencheur inconnu : {t}")
    lvl = np.asarray(lvl, dtype=float)
    md.cache[key] = lvl
    return lvl


def anti_top_key(spec: dict | None) -> str:
    if not spec:
        return ""
    t = spec["type"]
    sc = f"×{spec.get('scale', 0.0):g}"
    if t == "rise":
        return f"AT hausse {spec['hours']}h>{spec['max']*100:g}% {sc}"
    if t == "ext":
        return f"AT SMA{spec['days']}j+{spec['max']*100:g}% {sc}"
    if t == "rsi":
        return f"AT RSI{spec.get('n', 14)}j>{spec['max']:g} {sc}"
    raise ValueError(f"Filtre anti-sommet inconnu : {t}")


def entry_scale(md: MarketData, spec: dict | None) -> np.ndarray:
    """Multiplicateur du capital engagé à l'ouverture d'un cycle long (1 = normal,
    0 = entrée bloquée, 0,5 = demi-taille), calculé sur bougies clôturées :
      rise : clôture / plus bas des `hours` dernières heures − 1 > max ;
      ext  : clôture / SMA `days` jours (clôtures journalières) − 1 > max ;
      rsi  : RSI journalier (n = 14) > max.
    Une valeur indisponible (amorçage) n'active pas le filtre."""
    n = len(md.index)
    if not spec:
        return np.ones(n)
    key = "scale_" + anti_top_key(spec)
    if key in md.cache:
        return md.cache[key]
    t = spec["type"]
    if t == "rise":
        lo = md.h1["low"].rolling(int(spec["hours"]), min_periods=int(spec["hours"])).min()
        x = md.feat("close_1h") / ind.align(lo, "1h", md.index) - 1.0
    elif t == "ext":
        x = md.feat("close_1h") / ind.align(ind.sma(md.d1["close"], int(spec["days"])), "1d", md.index) - 1.0
    elif t == "rsi":
        x = ind.align(ind.rsi(md.d1["close"], int(spec.get("n", 14))), "1d", md.index)
    else:
        raise ValueError(f"Filtre anti-sommet inconnu : {t}")
    out = np.where(np.asarray(x, float) > float(spec["max"]), float(spec.get("scale", 0.0)), 1.0)
    md.cache[key] = out
    return out
