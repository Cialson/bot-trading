"""Analyse de l'hypothèse « la volatilité des cryptos baisse avec le temps »."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .backtest import label, run, venue_params
from .ladder import absorbable_drop
from .metrics import max_drawdown
from .signals import MarketData, market_from_frame

HOURS_YEAR = 24 * 365


# --------------------------------------------------------------------------- #
# 1. Volatilité réalisée et drawdowns par année
# --------------------------------------------------------------------------- #
def yearly_stats(md: MarketData) -> pd.DataFrame:
    d = md.d1_sim
    r = np.log(d["close"]).diff()
    rows = []
    for y, g in d.groupby(d.index.year):
        rr = r.loc[g.index].dropna()
        # pic = plus haute clôture précédente dans l'année (ouverture de l'année au départ)
        peak = np.maximum.accumulate(np.r_[g["open"].iloc[0], g["close"].to_numpy()[:-1]])
        dd = float((g["low"].to_numpy() / peak - 1).min())
        hr = np.log(md.h1["close"].loc[str(y)]).diff().dropna()
        rows.append({"asset": md.asset, "year": int(y), "days": len(g),
                     "vol_daily_ann": float(rr.std() * np.sqrt(365)),
                     "vol_hourly_ann": float(hr.std() * np.sqrt(HOURS_YEAR)),
                     "max_dd": min(dd, 0.0),
                     "return": float(g["close"].iloc[-1] / g["open"].iloc[0] - 1),
                     "worst_day": float(rr.min())})
    return pd.DataFrame(rows)


def vol_trend(yearly: pd.DataFrame, min_days: int = 180) -> pd.DataFrame:
    """Tendance de la volatilité annuelle : régression linéaire + tau de Kendall."""
    rows = []
    for a, g in yearly[yearly["days"] >= min_days].groupby("asset"):
        for col in ("vol_daily_ann", "max_dd"):
            lr = stats.linregress(g["year"], g[col])
            kt = stats.kendalltau(g["year"], g[col])
            rows.append({"asset": a, "metric": col, "n_years": len(g), "slope_per_year": lr.slope,
                         "r2": lr.rvalue ** 2, "p_value_ols": lr.pvalue,
                         "kendall_tau": kt.statistic, "p_value_kendall": kt.pvalue,
                         "first": g[col].iloc[0], "last": g[col].iloc[-1]})
    return pd.DataFrame(rows)


def rolling_vol(md: MarketData, window_days: int = 365) -> pd.Series:
    r = np.log(md.d1["close"]).diff()
    v = r.rolling(window_days, min_periods=int(window_days * 0.8)).std() * np.sqrt(365)
    return v.loc[md.d1_sim.index[0]:]


# --------------------------------------------------------------------------- #
# 2. Pire chute ultérieure vs seuils de liquidation
# --------------------------------------------------------------------------- #
def forward_drops(md: MarketData, horizons_months: list[int]) -> pd.DataFrame:
    """Pour chaque jour d : min(bas des H jours suivants) / clôture(d) − 1."""
    d = md.d1_sim
    out = pd.DataFrame(index=d.index)
    for hm in horizons_months:
        H = int(round(hm * 30.44))
        fut_min = d["low"].rolling(H, min_periods=H).min().shift(-H)
        out[f"drop_{hm}m"] = fut_min / d["close"] - 1
    out["asset"] = md.asset
    return out


def liquidation_thresholds(cfg: dict) -> pd.DataFrame:
    mmr = float(venue_params(cfg["costs"])[0][0])
    s = cfg["reference"]["safety_margin"]
    rows = [{"leverage": L, "n_tranches": N, "threshold": absorbable_drop(float(L), N, mmr, s),
             "threshold_theory": absorbable_drop(float(L), N, 0.0, 0.0)}
            for L in cfg["variants"]["leverages"] for N in cfg["variants"]["n_tranches"]]
    return pd.DataFrame(rows)


def breach_frequency(drops: pd.DataFrame, thresholds: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    rows = []
    for a, g in drops.groupby("asset"):
        for hm in horizons:
            col = f"drop_{hm}m"
            v = g[col].dropna()
            for t in thresholds.to_dict("records"):
                hit = v <= -t["threshold"]
                by_year = hit.groupby(v.index.year).mean()
                for y, f in by_year.items():
                    rows.append({"asset": a, "horizon_m": hm, "leverage": t["leverage"],
                                 "n_tranches": t["n_tranches"], "threshold": t["threshold"],
                                 "year": int(y), "freq": float(f), "n_days": int((v.index.year == y).sum())})
                rows.append({"asset": a, "horizon_m": hm, "leverage": t["leverage"], "n_tranches": t["n_tranches"],
                             "threshold": t["threshold"], "year": 0, "freq": float(hit.mean()), "n_days": len(v)})
    return pd.DataFrame(rows)


def worst_forward_drop_by_year(drops: pd.DataFrame, horizons: list[int]) -> pd.DataFrame:
    cols = [f"drop_{h}m" for h in horizons]
    g = drops.groupby(["asset", drops.index.year])[cols].min()
    g.index.names = ["asset", "year"]
    return g.reset_index()


# --------------------------------------------------------------------------- #
# 3. Performance par régime de volatilité et par année
# --------------------------------------------------------------------------- #
def regime_analysis(md: MarketData, cycles: pd.DataFrame, window_days: int = 30) -> tuple[pd.DataFrame, pd.Series]:
    """Cycles (mode réinjection) classés par quartile de vol réalisée au départ du cycle.

    La vol est mesurée sur les `window_days` jours CLÔTURÉS précédant le départ.
    """
    r = np.log(md.d1["close"]).diff()
    vol = (r.rolling(window_days, min_periods=window_days).std() * np.sqrt(365)).shift(1)
    q = vol.loc[md.d1_sim.index[0]:].dropna().quantile([0.25, 0.5, 0.75]).to_numpy()
    if cycles.empty:
        return pd.DataFrame(), pd.Series(q, index=["q25", "q50", "q75"])
    day = cycles["start"].dt.floor("1D")
    v = vol.reindex(day).to_numpy()
    reg = np.digitize(v, q) + 1
    reg = np.where(np.isnan(v), 0, reg)
    c = cycles.assign(vol=v, regime=reg, eq_ret=cycles["pnl"] / cycles["equity_before"])
    c = c[c["regime"] > 0]
    days_per_regime = pd.Series(np.digitize(vol.loc[md.d1_sim.index[0]:].dropna(), q) + 1).value_counts()
    g = c.groupby("regime").agg(n_cycles=("pnl", "size"), avg_ret=("ret", "mean"), median_ret=("ret", "median"),
                                 win_rate=("ret", lambda x: (x > 0).mean()), avg_tranches=("filled", "mean"),
                                 avg_days=("duration_h", lambda x: x.mean() / 24),
                                 ruins=("exit_type", lambda x: int((x == 3).sum())),
                                 log_growth=("eq_ret", lambda x: float(np.log1p(x.clip(lower=-0.9999)).sum())))
    g["days_in_regime"] = days_per_regime.reindex(g.index).to_numpy()
    g["cycles_per_month"] = g["n_cycles"] / (g["days_in_regime"] / 30.44)
    g["growth_per_year"] = np.expm1(g["log_growth"] / (g["days_in_regime"] / 365.25))
    g["vol_range"] = [f"<{q[0]:.0%}", f"{q[0]:.0%}–{q[1]:.0%}", f"{q[1]:.0%}–{q[2]:.0%}", f">{q[2]:.0%}"][:len(g)] \
        if len(g) == 4 else [str(i) for i in g.index]
    g["asset"] = md.asset
    return g.reset_index(), pd.Series(q, index=["q25", "q50", "q75"])


def yearly_strategy_returns(cycles: pd.DataFrame) -> pd.Series:
    """Rendement annuel composé des cycles clôturés dans l'année (mode réinjection :
    une ruine compte pour −100 % de l'équité engagée cette année-là)."""
    if cycles.empty:
        return pd.Series(dtype=float)
    r = (cycles["pnl"] / cycles["equity_before"]).clip(lower=-1.0)
    y = cycles["end"].dt.year
    return r.groupby(y).apply(lambda x: float(np.prod(1 + x) - 1))


# --------------------------------------------------------------------------- #
# 4. Stress test « volatilité actuelle »
# --------------------------------------------------------------------------- #
def rescale_frame(df: pd.DataFrame, s: float) -> pd.DataFrame:
    """Multiplie tous les log-rendements (O/H/L/C relatifs à la clôture précédente) par s."""
    c = df["close"].to_numpy()
    prev = np.r_[df["open"].iloc[0], c[:-1]]
    lr = {k: np.log(df[k].to_numpy() / prev) * s for k in ("open", "high", "low", "close")}
    new_c = prev[0] * np.exp(np.cumsum(lr["close"]))
    new_prev = np.r_[prev[0], new_c[:-1]]
    out = pd.DataFrame({k: new_prev * np.exp(lr[k]) for k in ("open", "high", "low")}, index=df.index)
    out["close"] = new_c
    out["volume"] = df["volume"].to_numpy()
    return out


def hourly_vol(close: pd.Series) -> float:
    r = np.log(close).diff().dropna()
    return float(r.std() * np.sqrt(HOURS_YEAR))


def stress_test(cfg: dict, mds: dict, confs: list[dict]) -> pd.DataFrame:
    sc = cfg["volatility"]["stress"]
    rows = []
    for a, md in mds.items():
        h = md.df
        last = h.index[-1]
        sigma_now = hourly_vol(h["close"].loc[last - pd.Timedelta(days=sc["reference_window_days"]):])
        for ep in sc["episodes"]:
            s0 = pd.Timestamp(ep["start"], tz="UTC")
            s1 = pd.Timestamp(ep["end"], tz="UTC") if ep.get("end") else last
            # amorçage des indicateurs borné par l'historique disponible (>= 30 jours)
            w0 = max(s0 - pd.Timedelta(days=sc["warmup_days"]), h.index[0])
            if s0 - w0 < pd.Timedelta(days=30) or s0 >= last:
                continue
            sl = slice(w0, s1)
            sub = h.loc[sl]
            fund = md.funding[h.index.get_indexer(sub.index)]
            sigma_ep = hourly_vol(sub["close"].loc[s0:])
            sigma_pre = hourly_vol(h["close"].loc[max(s0 - pd.Timedelta(days=365), h.index[0]):s0])
            i_start = int(sub.index.searchsorted(s0))
            for mode, s in (("historique", 1.0), ("A: vol de l'épisode -> vol actuelle", sigma_now / sigma_ep),
                            ("B: vol pré-épisode -> vol actuelle", sigma_now / sigma_pre)):
                frame = sub[["open", "high", "low", "close", "volume"]] if s == 1.0 else rescale_frame(sub, s)
                md2 = market_from_frame(a, frame, fund)
                ep_px = frame.iloc[i_start:]
                peak_to_trough = float((ep_px["low"] / ep_px["high"].cummax() - 1).min())
                from_start = float(ep_px["low"].min() / ep_px["open"].iloc[0] - 1)
                for conf in confs:
                    r = run(md2, conf, cfg, start_idx=i_start, reinject=False)
                    rr = run(md2, conf, cfg, start_idx=i_start, reinject=True)
                    n_ru = int((rr.cycles["exit_type"] == 3).sum()) if len(rr.cycles) else 0
                    rows.append({"asset": a, "episode": ep["name"], "mode": mode, "scale": s,
                                 "sigma_now": sigma_now, "sigma_episode": sigma_ep, "sigma_pre": sigma_pre,
                                 "max_drop_peak_trough": peak_to_trough, "max_drop_from_start": from_start,
                                 "label": label(conf), "ruined": bool(n_ru > 0), "n_ruins": n_ru,
                                 "return": float(r.equity.iloc[-1] / r.capital0 - 1),
                                 "max_dd": max_drawdown(np.r_[r.capital0, r.equity.to_numpy()]),
                                 "max_tranches": int(r.cycles["filled"].max()) if len(r.cycles) else 0})
    return pd.DataFrame(rows)
