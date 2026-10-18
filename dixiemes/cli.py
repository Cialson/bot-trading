"""Ligne de commande.

    python -m dixiemes download            # télécharge / met à jour le cache
    python -m dixiemes run                 # toutes les expériences -> results/
    python -m dixiemes report              # rapport HTML à partir de results/
    python -m dixiemes all                 # download + run + report
    python -m dixiemes reference           # étape 1 seule, affichée en console
    python -m dixiemes bull                # analyse « périodes haussières » + rapport dédié
    python -m dixiemes bull-report         # rapport « périodes haussières » seul
    python -m dixiemes switch              # bascule long / short selon le régime + rapport
    python -m dixiemes switch-report       # rapport de bascule seul
    python -m dixiemes best                # palmarès des meilleures performances + contrôles
    python -m dixiemes best-report
Options : --config fichier.yaml  --skip-mc  --skip-15m  --paths N
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from .config import load_config


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="dixiemes", description="Backtest de la stratégie des dixièmes")
    p.add_argument("command", choices=["download", "run", "report", "all", "reference", "bull", "bull-report",
                                       "switch", "switch-report", "best", "best-report"])
    p.add_argument("--config", default=None, help="fichier YAML de surcharge")
    p.add_argument("--refresh", action="store_true", help="retélécharger toutes les données")
    p.add_argument("--skip-mc", action="store_true")
    p.add_argument("--skip-15m", action="store_true")
    p.add_argument("--paths", type=int, default=None, help="nombre de chemins Monte Carlo")
    a = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass
    cfg = load_config(a.config)
    if a.paths:
        cfg["montecarlo"]["n_paths"] = a.paths

    if a.command in ("download", "all"):
        from .data import download_all
        print("Téléchargement des données…")
        download_all(cfg, refresh=a.refresh)
    if a.command == "reference":
        from .experiments import load_markets, stage1
        df = stage1(load_markets(cfg), cfg)
        cols = ["period", "asset", "total_return", "cagr", "bh_cagr", "max_dd", "sharpe", "n_cycles",
                "n_ruins", "n_ruins_reinject", "ruin_dates_reinject", "fees", "funding"]
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(df[cols].round(3).to_string(index=False))
    if a.command in ("run", "all"):
        from .pipeline import run_all
        run_all(cfg, skip_mc=a.skip_mc, skip_15m=a.skip_15m)
    if a.command == "bull":
        from .bull import run_bull
        run_bull(cfg)
    if a.command in ("bull", "bull-report"):
        from .report_bull import build_bull_report
        print(f"Rapport : {build_bull_report(cfg)}")
    if a.command == "switch":
        from .switch import run_switch
        run_switch(cfg)
    if a.command in ("switch", "switch-report"):
        from .report_switch import build_switch_report
        print(f"Rapport : {build_switch_report(cfg)}")
    if a.command == "best":
        from .best import run_best
        run_best(cfg)
    if a.command in ("best", "best-report"):
        from .report_best import build_best_report
        print(f"Rapport : {build_best_report(cfg)}")
    if a.command in ("report", "all"):
        from .report import build_report
        path = build_report(cfg)
        print(f"Rapport : {path}")


if __name__ == "__main__":
    main()
