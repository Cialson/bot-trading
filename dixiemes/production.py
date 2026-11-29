"""Stratégie de production (bot_spec/) : SOL, long filtré par la SMA 200 j de BTC.

    python -m dixiemes.production --config config/bybit_spot_sept2022.yaml

Rejoue la stratégie retenue et une petite grille autour d'elle (levier, tranches, TP)
avec les coûts de la configuration, plus une sensibilité aux hypothèses spot sur marge.
"""
from __future__ import annotations

import argparse
import copy

import pandas as pd

from .backtest import label, make_conf, run, venue_params
from .bull import regime_definitions
from .experiments import load_markets
from .ladder import absorbable_drop
from .metrics import compute_metrics
from .switch import side_arrays

PROD = {"trigger": {"type": "D6", "k": 1.0}, "tp": {"type": "T1", "target": 0.02}, "leverage": 4,
        "n_tranches": 10, "safety_margin": 0.005,
        "anti_top": {"type": "rise", "hours": 168, "max": 0.5, "scale": 0.5}}
REGIME = "SMA 200 j [BTC]"


def evaluate(cfg: dict, md, sides, conf: dict) -> dict:
    r = run(md, conf, cfg, reinject=False, sides=sides)
    m = compute_metrics(r, md.df["close"])
    cy = r.cycles
    mmr_long = float(venue_params(cfg["costs"])[0][0])
    return {"label": label(conf), "final": r.equity.iloc[-1], "total_return": m["total_return"],
            "cagr": m["cagr"], "max_dd": m["max_dd"], "n_cycles": len(cy), "ruins": int((cy["exit_type"] == 3).sum()),
            "fees": cy["fees"].sum(), "interest": cy["funding"].sum(),
            "worst_mae": cy["mae"].min() if len(cy) else 0.0,
            "absorbable": absorbable_drop(float(conf["leverage"]), int(conf["n_tranches"]), mmr_long,
                                          float(conf["safety_margin"]))}


def main(argv=None) -> None:
    from .config import load_config
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None)
    p.add_argument("--out", default=None, help="CSV de sortie")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    cfg["data"]["assets"] = {"SOL": cfg["data"]["assets"]["SOL"], "BTC": cfg["data"]["assets"]["BTC"]}
    mds = load_markets(cfg)
    defs = {d["name"]: d for d in regime_definitions(cfg, mds)}
    md = mds["SOL"]
    sides = side_arrays(defs[REGIME], md)["long"]
    rows = []

    def add(tag, c, conf):
        rows.append({"scenario": tag, **evaluate(c, md, sides, conf)})

    perp = copy.deepcopy(cfg)
    perp["costs"].update(venue="perp", fee_limit=0.0002, fee_market=0.0005)
    add("perp 0,02/0,05 %", perp, PROD)
    add("spot marge (config)", cfg, PROD)
    for fee in (0.001, 0.0015, 0.002):
        c = copy.deepcopy(cfg)
        c["costs"].update(fee_limit=fee, fee_market=fee)
        add(f"frais {fee:.2%}", c, PROD)
    for bm in (0.02, 0.10):
        c = copy.deepcopy(cfg)
        c["costs"]["spot_margin"]["borrow_mmr"] = bm
        add(f"MMR emprunt {bm:.0%}", c, PROD)
    c = copy.deepcopy(cfg)
    c["costs"]["spot_margin"]["liquidation_mmr"] = 1.0
    add("liquidation à 100 %", c, PROD)
    c = copy.deepcopy(cfg)
    c["costs"]["spot_margin"]["borrow_rate_annual"] = 0.15
    add("intérêts 15 %/an", c, PROD)
    for L in (2, 3, 4, 5, 6):
        for N in (10, 15, 20):
            for tp in (0.02, 0.03, 0.05):
                add("grille", cfg, make_conf(PROD, leverage=L, n_tranches=N, tp={"type": "T1", "target": tp}))
    df = pd.DataFrame(rows)
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 70):
        print(df.round(4).to_string(index=False))
    if a.out:
        df.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
