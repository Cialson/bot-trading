"""Exécution complète : expériences, validation, volatilité, Monte Carlo -> results/."""
from __future__ import annotations

import json
import pickle
import time

import numpy as np
import pandas as pd

from . import experiments as ex
from . import montecarlo as mc
from . import volatility as vol
from .backtest import label, make_conf, run
from .config import resolve


def _ruin_events(mds, confs, cfg) -> pd.DataFrame:
    rows = []
    for conf in confs:
        for a, md in mds.items():
            r = run(md, conf, cfg, reinject=True)
            for _, c in r.cycles[r.cycles["exit_type"] == 3].iterrows():
                rows.append({"asset": a, "label": label(conf), "cycle_start": c["start"], "ruin_date": c["end"],
                             "entry_price": c["entry"], "liquidation_price": c["exit"] / (1 - cfg["costs"]["slippage_liquidation"]),
                             "drop_from_entry": c["mae"], "tranches": int(c["filled"]),
                             "duration_days": c["duration_h"] / 24, "capital_lost": c["capital"],
                             "funding_paid": c["funding"]})
    return pd.DataFrame(rows).drop_duplicates()


def _curves(mds, confs, cfg) -> dict:
    out = {}
    for a, md in mds.items():
        d = {}
        for conf in confs:
            r = run(md, conf, cfg, reinject=False)
            d[label(conf)] = r.equity.resample("1D").last()
        first = next(iter(d.values()))
        px = md.df["close"].resample("1D").last().loc[first.index[0]:]
        d["Buy & hold"] = cfg["simulation"]["initial_capital"] * px / px.iloc[0]
        out[a] = pd.DataFrame(d)
    return out


def run_all(cfg: dict, skip_mc: bool = False, skip_15m: bool = False) -> dict:
    t0 = time.time()
    R: dict = {"config": cfg}
    mds = ex.load_markets(cfg)
    R["data_range"] = {a: (str(md.start), str(md.index[-1]), int(len(md.index) - md.index.searchsorted(md.start)))
                       for a, md in mds.items()}
    ref = cfg["reference"]

    # ---- étapes 1 à 3 -----------------------------------------------------
    R["stage1"] = ex.stage1(mds, cfg)
    R["stage2"], R["best_options"], R["anchor"] = ex.stage2(mds, cfg)
    R["stage3"] = ex.stage3(mds, cfg, R["best_options"])
    for per in ("is", "oos", "full"):
        R[f"rank3_{per}"] = ex.rank(R["stage3"], per, cfg)
    n_best = cfg["montecarlo"]["n_configs"]
    top = [json.loads(c) for c in R["rank3_is"]["conf"].head(n_best)]
    R["top_confs"] = top
    key_confs = [ref] + [c for c in top if c != ref]

    # ---- carte levier × tranches avec le meilleur déclencheur/TP -------------
    best = top[0]
    lev_confs = [make_conf(best, leverage=L, n_tranches=N)
                 for L in cfg["variants"]["leverages"] for N in cfg["variants"]["n_tranches"]]
    ex.log("Carte levier × tranches (meilleur déclencheur et TP)")
    R["levn_best"] = ex.evaluate(mds, lev_confs, cfg, "lev_n_best")

    # ---- validation -------------------------------------------------------
    allres = pd.concat([R["stage2"], R["stage3"], R["levn_best"]], ignore_index=True)
    R["collapse"] = ex.collapse_table(allres.drop_duplicates(["conf", "asset", "period"]), cfg)
    ex.log("Walk-forward")
    s3_confs = list(dict.fromkeys(R["stage3"]["conf"]))
    R["walk_forward"] = ex.walk_forward(mds, [json.loads(c) for c in s3_confs], cfg,
                                        {"référence": ref, "meilleure IS (étape 3)": top[0]})

    # ---- courbes, ruines --------------------------------------------------
    ex.log("Courbes de capital et événements de ruine")
    R["curves"] = _curves(mds, key_confs, cfg)
    ruin_confs = key_confs + [make_conf(ref, leverage=L, n_tranches=N)
                              for L in cfg["variants"]["leverages"] for N in cfg["variants"]["n_tranches"]]
    R["ruins"] = _ruin_events(mds, list({json.dumps(c, sort_keys=True): c for c in ruin_confs}.values()), cfg)
    R["tranche_dist"] = {}
    for conf in key_confs:
        for a, md in mds.items():
            r = run(md, conf, cfg, reinject=True)
            R["tranche_dist"][(a, label(conf))] = r.cycles["filled"].value_counts().reindex(
                range(1, conf["n_tranches"] + 1), fill_value=0)

    # ---- volatilité ---------------------------------------------------------
    ex.log("Analyse de volatilité")
    vc = cfg["volatility"]
    R["vol_yearly"] = pd.concat([vol.yearly_stats(md) for md in mds.values()], ignore_index=True)
    R["vol_trend"] = vol.vol_trend(R["vol_yearly"])
    R["vol_rolling"] = pd.DataFrame({a: vol.rolling_vol(md, 365) for a, md in mds.items()})
    R["vol_rolling_30"] = pd.DataFrame({a: vol.rolling_vol(md, 30) for a, md in mds.items()})
    drops = pd.concat([vol.forward_drops(md, vc["horizons_months"]) for md in mds.values()])
    R["thresholds"] = vol.liquidation_thresholds(cfg)
    R["breach"] = vol.breach_frequency(drops, R["thresholds"], vc["horizons_months"])
    R["worst_fwd"] = vol.worst_forward_drop_by_year(drops, vc["horizons_months"])
    regimes, yearly = [], []
    for conf in key_confs[:4]:
        for a, md in mds.items():
            r = run(md, conf, cfg, reinject=True)
            g, q = vol.regime_analysis(md, r.cycles, vc["regime_window_days"])
            if len(g):
                g["label"] = label(conf)
                regimes.append(g)
            ys = vol.yearly_strategy_returns(r.cycles)
            for y, v in ys.items():
                yearly.append({"asset": a, "label": label(conf), "year": int(y), "strategy_return": v})
    R["regimes"] = pd.concat(regimes, ignore_index=True)
    R["yearly_strategy"] = pd.DataFrame(yearly).merge(
        R["vol_yearly"][["asset", "year", "vol_daily_ann", "max_dd", "days"]], on=["asset", "year"], how="left")
    ex.log("Stress tests")
    R["stress"] = vol.stress_test(cfg, mds, key_confs)

    # ---- Monte Carlo ----------------------------------------------------------
    if not skip_mc:
        ex.log(f"Monte Carlo ({cfg['montecarlo']['n_paths']} chemins × {len(key_confs)} configs × {len(mds)} actifs)")
        R["mc_raw"] = mc.monte_carlo(cfg, mds, key_confs)
        R["mc"] = mc.summarize(R["mc_raw"])

    # ---- sensibilité 15 min ---------------------------------------------------
    if not skip_15m:
        ex.log("Contrôle de sensibilité en 15 min")
        R["sens_15m"] = ex.sensitivity_15m(cfg, key_confs[:4])

    R["elapsed_s"] = time.time() - t0
    ex.log(f"Terminé en {R['elapsed_s']:.0f} s")
    save(R, cfg)
    return R


def save(R: dict, cfg: dict) -> None:
    out = resolve(cfg["runtime"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.pkl", "wb") as f:
        pickle.dump(R, f)
    for k in ("stage1", "stage2", "stage3", "levn_best", "collapse", "ruins", "vol_yearly", "vol_trend",
              "breach", "regimes", "yearly_strategy", "stress", "mc", "sens_15m",
              "rank3_is", "rank3_oos", "rank3_full"):
        if k in R and isinstance(R[k], pd.DataFrame):
            R[k].to_csv(out / f"{k}.csv", index=False)
    if "walk_forward" in R:
        R["walk_forward"]["windows"].to_csv(out / "walk_forward.csv", index=False)


def load_results(cfg: dict) -> dict:
    with open(resolve(cfg["runtime"]["results_dir"]) / "results.pkl", "rb") as f:
        return pickle.load(f)
