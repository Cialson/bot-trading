"""Indicateurs de performance d'une simulation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import EXIT_END, EXIT_RUIN, EXIT_TP, EXIT_TRAIL

YEAR_DAYS = 365.25


def max_drawdown(eq: np.ndarray) -> float:
    eq = np.asarray(eq, float)
    if len(eq) == 0:
        return 0.0
    peak = np.maximum.accumulate(eq)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = np.where(peak > 0, eq / peak - 1.0, 0.0)
    return float(dd.min())


def cagr(start_val: float, end_val: float, days: float) -> float:
    if days <= 0 or start_val <= 0:
        return 0.0
    if end_val <= 0:
        return -1.0
    return (end_val / start_val) ** (YEAR_DAYS / days) - 1.0


def daily_ratios(equity: pd.Series) -> tuple[float, float]:
    d = equity.resample("1D").last().dropna()
    r = d.pct_change().dropna()
    r = r[np.isfinite(r)]
    if len(r) < 10 or r.std() == 0:
        return 0.0, 0.0
    sharpe = r.mean() / r.std() * np.sqrt(365)
    downside = np.sqrt((np.minimum(r, 0) ** 2).mean())
    sortino = r.mean() / downside * np.sqrt(365) if downside > 0 else 0.0
    return float(sharpe), float(sortino)


def compute_metrics(res, close: pd.Series) -> dict:
    """`res` : objet Result (voir backtest.py)."""
    eq = res.equity
    cy = res.cycles
    days = (eq.index[-1] - eq.index[0]) / pd.Timedelta("1D")
    e0, e1 = float(eq.iloc[0]), float(eq.iloc[-1])
    # point de départ = capital initial (la 1re bougie peut déjà être en position)
    e0 = res.capital0
    px = close.loc[eq.index[0]:eq.index[-1]]
    bh_ret = float(px.iloc[-1] / px.iloc[0] - 1.0)
    sharpe, sortino = daily_ratios(eq)
    mdd = max_drawdown(np.r_[e0, eq.to_numpy()])
    ann = cagr(e0, e1, days)
    months = days / (YEAR_DAYS / 12)
    n = len(cy)
    ruins = cy[cy["exit_type"] == EXIT_RUIN] if n else cy
    closed = cy[cy["exit_type"] != EXIT_END] if n else cy
    m = {
        "total_return": e1 / e0 - 1.0,
        "cagr": ann,
        "bh_return": bh_ret,
        "bh_cagr": cagr(1.0, 1.0 + bh_ret, days),
        "bh_max_dd": max_drawdown(px.to_numpy()),
        "max_dd": mdd,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": ann / abs(mdd) if mdd < 0 else (np.inf if ann > 0 else 0.0),
        "n_cycles": n,
        "cycles_per_month": n / months if months > 0 else 0.0,
        "avg_cycle_days": float(closed["duration_h"].mean() / 24) if len(closed) else np.nan,
        "max_cycle_days": float(cy["duration_h"].max() / 24) if n else np.nan,
        "time_in_position": float(res.in_pos.mean()),
        "worst_cycle": float(cy["ret"].min()) if n else 0.0,
        "win_rate": float((closed["pnl"] > 0).mean()) if len(closed) else np.nan,
        "avg_tranches": float(cy["filled"].mean()) if n else np.nan,
        "max_tranches": int(cy["filled"].max()) if n else 0,
        "n_ruins": int(len(ruins)),
        "ruin_dates": ", ".join(ruins["end"].dt.strftime("%Y-%m-%d")) if len(ruins) else "",
        "fees": float(cy["fees"].sum()) if n else 0.0,
        "funding": float(cy["funding"].sum()) if n else 0.0,
        "n_trail_exits": int((cy["exit_type"] == EXIT_TRAIL).sum()) if n else 0,
        "n_tp_exits": int((cy["exit_type"] == EXIT_TP).sum()) if n else 0,
        "final_equity": e1,
        "days": days,
    }
    return m


def tranche_distribution(cycles: pd.DataFrame, n_tranches: int) -> pd.Series:
    return cycles["filled"].value_counts().reindex(range(1, n_tranches + 1), fill_value=0)


def score(metrics_by_asset: list[dict], ruin_penalty: float = 100.0, aggregate: str = "min") -> float:
    """Score de robustesse (plus haut = mieux) :
    agrégat sur les actifs (min par défaut : la config doit tenir sur TOUS les
    actifs) du Calmar plafonné à 10, − pénalité × nombre TOTAL de ruines
    (comptées en mode réinjection quand disponible)."""
    if not metrics_by_asset:
        return -np.inf
    calmars, ruins = [], 0
    for m in metrics_by_asset:
        c = m["calmar"]
        calmars.append(10.0 if not np.isfinite(c) else min(c, 10.0))
        r = m.get("n_ruins_reinject", np.nan)
        ruins += m["n_ruins"] if r is None or not np.isfinite(r) else r
    agg = np.min(calmars) if aggregate == "min" else np.median(calmars)
    return float(agg - ruin_penalty * ruins)
