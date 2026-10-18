"""Données de marché : téléchargement Binance, cache Parquet, funding.

Sources :
- Bougies spot : fichiers publics https://data.binance.vision (zips mensuels),
  complétés par l'API REST publique pour le mois courant.
- Funding : API publique des perpétuels USDT-M Binance (fapi/v1/fundingRate),
  utilisée comme approximation du funding de Bybit (mêmes contrats linéaires USDT).
"""
from __future__ import annotations

import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from .config import resolve

VISION_URL = "https://data.binance.vision/data/spot/monthly/klines/{sym}/{tf}/{sym}-{tf}-{ym}.zip"
REST_KLINES = "https://api.binance.com/api/v3/klines"
REST_FUNDING = "https://fapi.binance.com/fapi/v1/fundingRate"
COLS = ["open_time", "open", "high", "low", "close", "volume"]
TF_DELTA = {"15m": pd.Timedelta("15min"), "1h": pd.Timedelta("1h"), "4h": pd.Timedelta("4h"), "1d": pd.Timedelta("1D"), "1w": pd.Timedelta("7D")}

WARMUP = pd.Timedelta("30D")   # départ par défaut : 30 jours après la 1re bougie (amorçage)
PRE_START_HISTORY = pd.Timedelta("400D")   # historique conservé avant simulation.start (stress tests)

_session = requests.Session()


def _get(url: str, params: dict | None = None, retries: int = 5) -> requests.Response | None:
    for i in range(retries):
        try:
            r = _session.get(url, params=params, timeout=60)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except requests.RequestException:
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"Téléchargement impossible : {url} {params}")


def _to_datetime(ts: pd.Series) -> pd.Series:
    # Binance est passé aux microsecondes en 2025 dans les fichiers spot.
    ts = ts.astype("int64")
    us = ts > 10**14
    ms = ts.where(~us, ts // 1000)
    return pd.to_datetime(ms, unit="ms", utc=True)


def _parse_csv(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw), header=None, usecols=range(6))
    if not str(df.iloc[0, 0]).isdigit():   # certains fichiers ont un en-tête
        df = df.iloc[1:]
    df.columns = COLS
    df["open_time"] = _to_datetime(df["open_time"])
    for c in COLS[1:]:
        df[c] = df[c].astype(float)
    return df


def _download_month(sym: str, tf: str, ym: str) -> pd.DataFrame | None:
    r = _get(VISION_URL.format(sym=sym, tf=tf, ym=ym))
    if r is None:
        return None
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        return _parse_csv(z.read(z.namelist()[0]))


def _download_rest(sym: str, tf: str, start: pd.Timestamp) -> pd.DataFrame:
    rows, t = [], int(start.timestamp() * 1000)
    while True:
        r = _get(REST_KLINES, {"symbol": sym, "interval": tf, "startTime": t, "limit": 1000})
        data = r.json() if r is not None else []
        if not data:
            break
        rows.extend(d[:6] for d in data)
        t = data[-1][0] + 1
        if len(data) < 1000:
            break
    if not rows:
        return pd.DataFrame(columns=COLS)
    df = pd.DataFrame(rows, columns=COLS)
    df["open_time"] = _to_datetime(df["open_time"])
    for c in COLS[1:]:
        df[c] = df[c].astype(float)
    return df


def _months(start: str, end: pd.Timestamp) -> list[str]:
    return [p.strftime("%Y-%m") for p in pd.period_range(start, end.strftime("%Y-%m"), freq="M")]


def kline_path(cfg: dict, sym: str, tf: str) -> Path:
    return resolve(cfg["data"]["cache_dir"]) / f"klines_{sym}_{tf}.parquet"


def funding_path(cfg: dict, sym: str) -> Path:
    return resolve(cfg["data"]["cache_dir"]) / f"funding_{sym}.parquet"


def download_klines(cfg: dict, asset: str, tf: str, refresh: bool = False) -> pd.DataFrame:
    a = cfg["data"]["assets"][asset]
    sym, path = a["symbol"], kline_path(cfg, a["symbol"], tf)
    now = pd.Timestamp.now(tz="UTC")
    existing = None
    start_month = a["start"]
    if path.exists() and not refresh:
        existing = pd.read_parquet(path)
        last = existing["open_time"].max()
        if now - last < TF_DELTA[tf] * 2:
            return existing
        # on retélécharge à partir du mois de la dernière bougie
        start_month = last.strftime("%Y-%m")
        existing = existing[existing["open_time"] < pd.Timestamp(start_month + "-01", tz="UTC")]
    months = _months(start_month, now)
    with ThreadPoolExecutor(max_workers=8) as ex:
        parts = list(ex.map(lambda ym: _download_month(sym, tf, ym), months))
    parts = [p for p in parts if p is not None and len(p)]
    frames = ([existing] if existing is not None else []) + parts
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLS)
    tail_start = df["open_time"].max() + TF_DELTA[tf] if len(df) else pd.Timestamp(a["start"] + "-01", tz="UTC")
    tail = _download_rest(sym, tf, tail_start)
    df = pd.concat([df, tail], ignore_index=True)
    df = df.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)
    # On ne garde pas la bougie en cours (non clôturée).
    df = df[df["open_time"] + TF_DELTA[tf] <= now]
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def download_funding(cfg: dict, asset: str, refresh: bool = False) -> pd.DataFrame:
    sym = cfg["data"]["assets"][asset]["symbol"]
    path = funding_path(cfg, sym)
    start = pd.Timestamp(cfg["data"]["funding_start"], tz="UTC")
    existing = None
    if path.exists() and not refresh:
        existing = pd.read_parquet(path)
        if len(existing):
            start = existing["time"].max() + pd.Timedelta("1ms")
    rows, t = [], int(start.timestamp() * 1000)
    while True:
        r = _get(REST_FUNDING, {"symbol": sym, "startTime": t, "limit": 1000})
        data = r.json() if r is not None else []
        if not data:
            break
        rows.extend((d["fundingTime"], float(d["fundingRate"])) for d in data)
        t = data[-1]["fundingTime"] + 1
        if len(data) < 1000:
            break
        time.sleep(0.2)
    new = pd.DataFrame(rows, columns=["time", "rate"])
    new["time"] = pd.to_datetime(new["time"], unit="ms", utc=True)
    df = pd.concat([existing, new], ignore_index=True) if existing is not None else new
    df = df.drop_duplicates("time").sort_values("time").reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return df


def download_all(cfg: dict, refresh: bool = False) -> None:
    for asset in cfg["data"]["assets"]:
        for tf in cfg["data"]["timeframes"]:
            df = download_klines(cfg, asset, tf, refresh)
            print(f"  {asset} {tf}: {len(df):>7} bougies  {df['open_time'].min()} -> {df['open_time'].max()}")
        if cfg["costs"]["funding_source"] == "binance":
            f = download_funding(cfg, asset, refresh)
            print(f"  {asset} funding: {len(f)} points depuis {f['time'].min()}")


# --------------------------------------------------------------------------- #
# Chargement pour la simulation
# --------------------------------------------------------------------------- #
def load_klines(cfg: dict, asset: str, tf: str) -> pd.DataFrame:
    """Bougies sur une grille régulière (index = heure d'ouverture UTC).

    Les bougies manquantes (maintenances Binance) sont remplacées par des
    bougies plates au dernier prix de clôture, volume nul.
    """
    sym = cfg["data"]["assets"][asset]["symbol"]
    path = kline_path(cfg, sym, tf)
    if not path.exists():
        download_klines(cfg, asset, tf)
    df = pd.read_parquet(path).set_index("open_time").sort_index()
    end = cfg["data"].get("end")
    if end:
        df = df[df.index <= pd.Timestamp(end, tz="UTC")]
    full = pd.date_range(df.index[0], df.index[-1], freq=TF_DELTA[tf])
    df = df.reindex(full)
    missing = df["close"].isna()
    df["close"] = df["close"].ffill()
    for c in ("open", "high", "low"):
        df[c] = df[c].fillna(df["close"])
    df["volume"] = df["volume"].fillna(0.0)
    df["gap"] = missing
    df.index.name = "open_time"
    return df


def funding_per_bar(cfg: dict, asset: str, index: pd.DatetimeIndex, tf: str) -> np.ndarray:
    """Taux de funding (fraction du notionnel) payé par les longs à la fin de chaque bougie.

    Le taux Binance de l'événement t_i couvre la période (t_{i-1}, t_i] : il est
    réparti uniformément sur chaque heure de cette période (lissage horaire ; Bybit le
    prélève en une fois à chaque échéance, toutes les 8 h en général).
    """
    bar_h = TF_DELTA[tf] / pd.Timedelta("1h")
    default_h = cfg["costs"]["funding_default_annual"] / (365 * 24)
    out = np.full(len(index), default_h * bar_h)
    if cfg["costs"]["funding_source"] != "binance":
        return out
    sym = cfg["data"]["assets"][asset]["symbol"]
    path = funding_path(cfg, sym)
    if not path.exists():
        download_funding(cfg, asset)
    f = pd.read_parquet(path).sort_values("time")
    if f.empty:
        return out
    f = f.assign(t=f["time"].dt.floor("1h"))
    period_h = f["t"].diff().dt.total_seconds().div(3600).fillna(8.0).clip(lower=1.0, upper=8.0)
    f["rate_h"] = f["rate"] / period_h
    bar_end = pd.DataFrame({"end": index + TF_DELTA[tf]})
    m = pd.merge_asof(bar_end, f[["t", "rate_h"]].rename(columns={"t": "end"}),
                      on="end", direction="forward")
    rate = m["rate_h"].to_numpy()
    first, last = f["t"].iloc[0], f["t"].iloc[-1]
    ends = bar_end["end"]
    known = (ends > first - pd.Timedelta("8h")) & (ends <= last)
    out[known.to_numpy()] = rate[known.to_numpy()] * bar_h
    # Après le dernier point connu : on prolonge le dernier taux observé.
    after = (ends > last).to_numpy()
    out[after] = f["rate_h"].iloc[-1] * bar_h
    return out
