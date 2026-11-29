"""Interface entre une configuration de stratégie et le moteur numba."""
from __future__ import annotations

import copy
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import TF_DELTA, WARMUP  # noqa: F401  (WARMUP réexporté)
from .engine import TP_ATR, TP_DEGRESSIVE, TP_FIXED, simulate
from .ladder import spot_margin_mmr
from .metrics import compute_metrics
from .signals import MarketData, anti_top_key, entry_levels, entry_scale, trigger_key



# --------------------------------------------------------------------------- #
# Configurations de stratégie : dict {trigger, tp, leverage, n_tranches, safety_margin}
# --------------------------------------------------------------------------- #
def tp_key(spec: dict) -> str:
    t = spec["type"]
    if t == "T1":
        return f"T1_{spec['target']*100:g}%"
    if t == "T2":
        return f"T2_k{spec['k']:g}"
    if t == "T3":
        return f"T3_{spec['initial']*100:g}%-{spec['reduction']*100:g}%"
    return f"T4[{tp_key(spec['base'])}]_m{spec['m']:g}"


def make_conf(ref: dict, **changes) -> dict:
    c = copy.deepcopy(ref)
    c.update(copy.deepcopy(changes))
    return c


def conf_id(conf: dict) -> str:
    return json.dumps(conf, sort_keys=True)


def _tp_params(spec: dict, cfg: dict):
    """-> (mode, a, b, floor, trail, m)"""
    floor = cfg["tp_options"]["t3_floor_net"]
    t = spec["type"]
    if t == "T1":
        return TP_FIXED, spec["target"], 0.0, 0.0, False, 0.0
    if t == "T2":
        return TP_ATR, spec["k"], 0.0, 0.0, False, 0.0
    if t == "T3":
        return TP_DEGRESSIVE, spec["initial"], spec["reduction"], floor, False, 0.0
    if t == "T4":
        mode, a, b, fl, _, _ = _tp_params(spec["base"], cfg)
        return mode, a, b, fl, True, spec["m"]
    raise ValueError(f"TP inconnu : {t}")


def venue_params(costs: dict) -> tuple[np.ndarray, bool, np.ndarray]:
    """-> (MMR par sens [long, short], mode emprunt, taux d'intérêt horaires [long, short]).

    `costs.venue` : perp (perpétuel linéaire : MMR + funding) ou spot_margin
    (spot sur marge croisée : liquidation au niveau du compte, intérêts d'emprunt)."""
    if costs.get("venue", "perp") == "spot_margin":
        sm = costs["spot_margin"]
        mmr = spot_margin_mmr(sm["borrow_mmr"], sm["collateral_ratio"], sm["liquidation_mmr"])
        rates = (sm["borrow_rate_annual"] / 8760.0, sm["borrow_rate_annual_base"] / 8760.0)
        return np.array(mmr, dtype=np.float64), True, np.array(rates, dtype=np.float64)
    mmr = float(costs["maintenance_margin_rate"])
    return np.array([mmr, mmr]), False, np.zeros(2)


def _ts(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


@dataclass
class Result:
    conf: dict
    equity: pd.Series
    in_pos: np.ndarray
    cycles: pd.DataFrame
    capital0: float
    injected: float
    metrics: dict | None = None


def side_conf(conf: dict, side: int) -> dict:
    """Paramètres effectifs d'un sens : le long utilise `conf`, le short `conf`
    surchargé par `conf["short"]` (leverage, n_tranches, safety_margin, trigger, tp)."""
    if side > 0:
        return conf
    c = {k: v for k, v in conf.items() if k != "short"}
    c.update(conf.get("short") or {})
    return c


def label(conf: dict) -> str:
    base = f"{trigger_key(conf['trigger'])} | {tp_key(conf['tp'])} | x{conf['leverage']} N{conf['n_tranches']}"
    sh = conf.get("short")
    if sh:
        sc = side_conf(conf, -1)
        parts = []
        if "trigger" in sh:
            parts.append(trigger_key(sc["trigger"]))
        if "tp" in sh:
            parts.append(tp_key(sc["tp"]))
        parts.append(f"x{sc['leverage']} N{sc['n_tranches']}")
        base += " || short " + " | ".join(parts)
    if conf.get("anti_top"):
        base += " | " + anti_top_key(conf["anti_top"])
    return base


def _side_inputs(md, conf, cfg, side):
    sc = side_conf(conf, side)
    mode, a, b, floor, trail, m = _tp_params(sc["tp"], cfg)
    lvl = entry_levels(md, sc["trigger"], side).copy()
    atr_tp = md.feat("atr_1d")
    atr_trail = md.feat("atr_1h" if cfg["tp_options"]["trail_atr_tf"] == "1h" else "atr_1d")
    # Pas d'entrée tant que les indicateurs nécessaires ne sont pas disponibles.
    if mode == TP_ATR:
        lvl[~np.isfinite(atr_tp)] = np.nan
    if trail:
        lvl[~np.isfinite(atr_trail)] = np.nan
    d6 = float(sc["trigger"]["k"]) if sc["trigger"]["type"] == "D6" else 0.0
    return lvl, (float(sc["leverage"]), int(sc["n_tranches"]), float(sc.get("safety_margin", 0.005)),
                 mode, float(a), float(b), float(floor), bool(trail), float(m), d6)


def run(md: MarketData, conf: dict, cfg: dict, start=None, end=None,
        reinject: bool | None = None, capital0: float | None = None,
        start_idx: int | None = None, active: np.ndarray | None = None,
        regime_exit: str = "close", sides: np.ndarray | None = None) -> Result:
    """Simule `conf` sur `md` entre start et end (horodatages ou None).

    `active` : masque booléen des bougies où le bot (long) peut ouvrir un cycle.
    `sides`  : alternative à `active` : sens autorisé par bougie (+1 long,
               −1 short, 0 coupé) — bascule long/short.
    `regime_exit` : "close" (fermeture au marché à la coupure / bascule) ou
               "finish" (le cycle en cours va à son terme)."""
    idx = md.index
    i0 = start_idx if start_idx is not None else int(idx.searchsorted(
        max(_ts(start) if start is not None else md.start, md.start)))
    i1 = len(idx) if end is None else int(idx.searchsorted(_ts(end), side="right"))
    sim, costs = cfg["simulation"], cfg["costs"]
    reinject = (sim["on_ruin"] == "reinject") if reinject is None else reinject
    capital0 = sim["initial_capital"] if capital0 is None else capital0

    if sides is None:
        sides = np.ones(len(idx), dtype=np.int64) if active is None else np.asarray(active, dtype=np.int64)
    sides = np.asarray(sides, dtype=np.int64)
    n = len(idx)
    lvl_long, pl = _side_inputs(md, conf, cfg, 1)
    if (sides < 0).any():
        lvl_short, ps = _side_inputs(md, conf, cfg, -1)
    else:
        lvl_short, ps = np.full(n, np.nan), pl
    arr = lambda i, dt: np.array([pl[i], ps[i]], dtype=dt)
    o, h, l, c = md.arrays
    mmr2, borrow, brate2 = venue_params(costs)
    out = simulate(o, h, l, c, md.funding, lvl_long, lvl_short, md.feat("atr_1h"), md.feat("atr_1d"),
                   md.feat("atr_1h" if cfg["tp_options"]["trail_atr_tf"] == "1h" else "atr_1d"),
                   i0, i1, float(capital0), float(sim["capital_fraction_per_cycle"]),
                   float(sim.get("fixed_stake") or 0.0), bool(reinject),
                   sides, 1 if regime_exit == "close" else 0, entry_scale(md, conf.get("anti_top")),
                   arr(0, np.float64), arr(1, np.int64), arr(2, np.float64), arr(3, np.int64),
                   arr(4, np.float64), arr(5, np.float64), arr(6, np.float64), arr(7, np.bool_),
                   arr(8, np.float64), arr(9, np.float64),
                   mmr2, float(costs["fee_limit"]), float(costs["fee_market"]),
                   float(costs["slippage_market"]), float(costs["slippage_liquidation"]),
                   bool(costs["ruin_loses_all_engaged"]), float(cfg["tp_options"]["trail_floor_net"]),
                   borrow, brate2)
    (eq, in_pos, ncy, cs, ce, cf, ct, ccap, cpnl, cfee, cfund, cent, cex, cmae, ceqb, injected, cside) = out
    sl = slice(i0, i1)
    equity = pd.Series(eq[sl], index=idx[sl])
    cycles = pd.DataFrame({
        "start": idx[cs], "end": idx[ce], "side": cside, "filled": cf, "exit_type": ct, "capital": ccap,
        "pnl": cpnl, "fees": cfee, "funding": cfund, "entry": cent, "exit": cex, "mae": cmae,
        "equity_before": ceqb,
    })
    if len(cycles):
        cycles["ret"] = cycles["pnl"] / cycles["capital"]
        cycles["duration_h"] = (ce - cs + 1) * (TF_DELTA[md.tf] / pd.Timedelta("1h"))
    else:
        cycles["ret"] = []
        cycles["duration_h"] = []
    return Result(conf, equity, in_pos[sl], cycles, float(capital0), float(injected))


def run_metrics(md: MarketData, conf: dict, cfg: dict, start=None, end=None,
                with_ruins: bool = True) -> dict:
    """Simulation en mode « arrêt » + comptage des ruines en mode « réinjection »."""
    r = run(md, conf, cfg, start, end, reinject=False)
    met = compute_metrics(r, md.df["close"])
    if with_ruins:
        rr = run(md, conf, cfg, start, end, reinject=True)
        ru = rr.cycles[rr.cycles["exit_type"] == 3]
        met["n_ruins_reinject"] = int(len(ru))
        met["ruin_dates_reinject"] = ", ".join(ru["end"].dt.strftime("%Y-%m-%d"))
    met.update(asset=md.asset, label=label(conf), conf=conf_id(conf))
    return met


def run_grid(mds: dict[str, MarketData], confs: list[dict], cfg: dict, start=None, end=None,
             n_jobs: int | None = None, with_ruins: bool = True) -> pd.DataFrame:
    """Toutes les configurations × tous les actifs (threads : le moteur libère le GIL)."""
    jobs = [(a, c) for c in confs for a in mds]
    n_jobs = n_jobs or cfg["runtime"].get("n_jobs", -1)
    workers = None if n_jobs in (-1, None) else n_jobs
    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(lambda ac: run_metrics(mds[ac[0]], ac[1], cfg, start, end, with_ruins), jobs))
    return pd.DataFrame(rows)
