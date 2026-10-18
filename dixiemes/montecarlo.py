"""Monte Carlo par rééchantillonnage en blocs des rendements récents.

Chaque chemin synthétique concatène des blocs de `block_days` jours de bougies
1h tirés au hasard (avec remise) dans l'historique depuis `start`. Les bougies
sont rééchantillonnées sous forme de log-rendements O/H/L/C relatifs à la
clôture précédente, ce qui préserve la forme intra-bougie et le regroupement de
la volatilité à l'intérieur d'un bloc. Le funding est tiré avec les mêmes blocs.
Les indicateurs sont amorcés sur les `warmup_days` derniers jours RÉELS.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .backtest import label, run
from .metrics import max_drawdown
from .signals import MarketData, market_from_frame

HOURS_YEAR = 8766


def _pool(md: MarketData, start: str):
    d = md.df.loc[pd.Timestamp(start, tz="UTC"):]
    prev = d["close"].shift(1).to_numpy()
    prev[0] = d["open"].iloc[0]
    r = np.column_stack([np.log(d[k].to_numpy() / prev) for k in ("open", "high", "low", "close")])
    f = md.funding[md.df.index.get_indexer(d.index)]
    return r, f


def _paths_chunk(seeds, cfg, confs, warm, warm_fund, pool, pool_fund, n_bars, block, asset):
    out = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        nb = int(np.ceil(n_bars / block))
        starts = rng.integers(0, len(pool) - block, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n_bars]
        r, fund = pool[idx], pool_fund[idx]
        c = warm["close"].iloc[-1] * np.exp(np.cumsum(r[:, 3]))
        prev = np.r_[warm["close"].iloc[-1], c[:-1]]
        syn = pd.DataFrame({"open": prev * np.exp(r[:, 0]), "high": prev * np.exp(r[:, 1]),
                            "low": prev * np.exp(r[:, 2]), "close": c, "volume": 0.0},
                           index=pd.date_range(warm.index[-1] + pd.Timedelta("1h"), periods=n_bars, freq="1h"))
        frame = pd.concat([warm[["open", "high", "low", "close", "volume"]], syn])
        md = market_from_frame(asset, frame, np.r_[warm_fund, fund])
        i0 = len(warm)
        for conf in confs:
            res = run(md, conf, cfg, start_idx=i0, reinject=False)
            eq = res.equity.to_numpy()
            ruins = res.cycles[res.cycles["exit_type"] == 3]
            t_ruin = (ruins["end"].iloc[0] - res.equity.index[0]) / pd.Timedelta("365.25D") if len(ruins) else np.inf
            i1y = min(HOURS_YEAR, len(eq) - 1)
            out.append({"seed": seed, "label": label(conf), "t_ruin_years": t_ruin,
                        "ret_1y": eq[i1y] / res.capital0 - 1, "ret_end": eq[-1] / res.capital0 - 1,
                        "max_dd": max_drawdown(np.r_[res.capital0, eq]),
                        "bh_end": syn["close"].iloc[-1] / warm["close"].iloc[-1] - 1,
                        "path_max_drop": float((syn["low"] / syn["high"].cummax() - 1).min())})
    return out


def monte_carlo(cfg: dict, mds: dict, confs: list[dict]) -> pd.DataFrame:
    mc = cfg["montecarlo"]
    n_bars = int(mc["horizon_years"] * HOURS_YEAR)
    block = int(mc["block_days"] * 24)
    warm_bars = cfg["volatility"]["stress"]["warmup_days"] * 24
    seeds = np.random.SeedSequence(mc["seed"]).generate_state(mc["n_paths"])
    chunks = np.array_split(seeds, max(1, min(len(seeds), 48)))
    rows = []
    for a, md in mds.items():
        pool, pool_fund = _pool(md, mc["start"])
        warm = md.df.iloc[-warm_bars:]
        warm_fund = md.funding[-warm_bars:]
        res = Parallel(n_jobs=cfg["runtime"]["n_jobs"])(
            delayed(_paths_chunk)(list(ch), cfg, confs, warm, warm_fund, pool, pool_fund, n_bars, block, a)
            for ch in chunks)
        for part in res:
            for r in part:
                r["asset"] = a
                rows.append(r)
    return pd.DataFrame(rows)


def summarize(mc: pd.DataFrame) -> pd.DataFrame:
    g = mc.groupby(["asset", "label"])
    return pd.DataFrame({
        "p_ruin_1y": g["t_ruin_years"].apply(lambda x: (x <= 1).mean()),
        "p_ruin_3y": g["t_ruin_years"].apply(lambda x: (x <= 3).mean()),
        "median_ret_1y": g["ret_1y"].median(),
        "median_ret_3y": g["ret_end"].median(),
        "p5_ret_3y": g["ret_end"].quantile(0.05),
        "p_loss_3y": g["ret_end"].apply(lambda x: (x < 0).mean()),
        "median_max_dd": g["max_dd"].median(),
        "median_bh_3y": g["bh_end"].median(),
        "n_paths": g.size(),
    }).reset_index()
