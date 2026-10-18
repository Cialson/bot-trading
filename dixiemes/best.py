"""Palmarès des meilleures performances et contrôles de robustesse.

1. Grille unifiée : échelle long toujours active, long filtré par un régime,
   bascule long/short (short x2 ou x3) — déclencheurs × TP × levier × tranches.
2. Palmarès brut (CAGR moyen sur les actifs) et palmarès robuste (score IS).
3. Contrôles des meilleures configurations :
   - sensibilité à la date de départ (un départ par mois) ;
   - comportement hors de la période choisie (historique complet).
"""
from __future__ import annotations

import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from .backtest import conf_id, label, make_conf, run
from .bull import regime_definitions
from .config import resolve
from .experiments import load_markets, log, periods
from .metrics import compute_metrics, score
from .switch import side_arrays

ALWAYS = "Aucun filtre (long permanent)"


def strategy_name(regime: str, mode: str) -> str:
    if regime == ALWAYS:
        return ALWAYS
    return f"{'Long filtré' if mode == 'long' else 'Bascule'} — {regime}"


def build_jobs(cfg: dict) -> list[tuple[str, str, dict]]:
    b, ref, var = cfg["best"], cfg["reference"], cfg["variants"]
    longs = [make_conf(ref, trigger=t, tp=p, leverage=L, n_tranches=N)
             for t in b["triggers"] for p in b["tps"] for L in var["leverages"] for N in var["n_tranches"]]
    jobs = [(ALWAYS, "long", c) for c in longs]
    for reg in b["regimes"]:
        jobs += [(reg, "long", c) for c in longs]
        for sl, sn in b["short_ladders"]:
            jobs += [(reg, "switch", make_conf(c, short={"leverage": sl, "n_tranches": sn})) for c in longs]
    return jobs


def _sides(defs_by_name, md, regime, mode):
    if regime == ALWAYS:
        return np.ones(len(md.index), dtype=np.int64)
    return side_arrays(defs_by_name[regime], md)[mode]


def _eval(cfg, md, conf, sides, start=None, end=None) -> dict:
    r = run(md, conf, cfg, start, end, reinject=False, sides=sides)
    m = compute_metrics(r, md.df["close"])
    # sans ruine en mode « arrêt », la simulation « réinjection » est identique
    rr = run(md, conf, cfg, start, end, reinject=True, sides=sides) if m["n_ruins"] > 0 else r
    ru = rr.cycles[rr.cycles["exit_type"] == 3]
    return {"cagr": m["cagr"], "total_return": m["total_return"], "max_dd": m["max_dd"], "sharpe": m["sharpe"],
            "calmar": m["calmar"], "n_ruins": m["n_ruins"], "n_ruins_reinject": int(len(ru)),
            "ruin_dates": ", ".join(f"{d:%Y-%m-%d}{'L' if s > 0 else 'S'}" for d, s in zip(ru["end"], ru["side"])),
            "funding": m["funding"], "fees": m["fees"], "bh_cagr": m["bh_cagr"], "n_cycles": m["n_cycles"]}


def grid(cfg, mds, defs_by_name, jobs, pers) -> pd.DataFrame:
    tasks = []
    for regime, mode, conf in jobs:
        for a, md in mds.items():
            sd = _sides(defs_by_name, md, regime, mode)
            for pname, (s, e) in pers.items():
                tasks.append((regime, mode, conf, a, md, sd, pname, s, e))

    def one(t):
        regime, mode, conf, a, md, sd, pname, s, e = t
        out = _eval(cfg, md, conf, sd, s, e)
        out.update(strategy=strategy_name(regime, mode), regime=regime, mode=mode, asset=a, period=pname,
                   label=label(conf), conf=conf_id(conf))
        return out

    with ThreadPoolExecutor() as ex:
        return pd.DataFrame(list(ex.map(one, tasks)))


def aggregate(df: pd.DataFrame, period: str, cfg: dict) -> pd.DataFrame:
    pen = cfg["selection"]["ruin_penalty"]
    rows = []
    for (st, cid), g in df[df["period"] == period].groupby(["strategy", "conf"], sort=False):
        recs = g.to_dict("records")
        row = {"strategy": st, "conf": cid, "label": g["label"].iloc[0], "regime": g["regime"].iloc[0],
               "mode": g["mode"].iloc[0], "score": score(recs, pen, cfg["selection"].get("aggregate", "min")),
               "cagr_mean": g["cagr"].mean(), "cagr_min": g["cagr"].min(), "max_dd_worst": g["max_dd"].min(),
               "sharpe_mean": g["sharpe"].mean(), "ruins_total": int(g["n_ruins_reinject"].sum())}
        for _, r in g.iterrows():
            row[f"cagr {r['asset']}"] = r["cagr"]
            row[f"dd {r['asset']}"] = r["max_dd"]
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def start_sensitivity(cfg_full, mds_full, defs_full, picks, first, last) -> pd.DataFrame:
    starts = pd.date_range(first, last, freq="MS", tz="UTC")
    tasks = []
    for p in picks:
        conf = json.loads(p["conf"])
        for a, md in mds_full.items():
            sd = _sides(defs_full, md, p["regime"], p["mode"])
            for s in starts:
                if s < md.start:
                    continue
                tasks.append((p, conf, a, md, sd, s))

    def one(t):
        p, conf, a, md, sd, s = t
        out = _eval(cfg_full, md, conf, sd, s, None)
        return {"strategy": p["strategy"], "label": p["label"], "key": p["key"], "asset": a, "start": s,
                "cagr": out["cagr"], "max_dd": out["max_dd"], "n_ruins_reinject": out["n_ruins_reinject"],
                "ruined": out["n_ruins"] > 0, "ruin_dates": out["ruin_dates"]}

    with ThreadPoolExecutor() as ex:
        return pd.DataFrame(list(ex.map(one, tasks)))


def out_of_period(cfg_full, mds_full, defs_full, picks, windows) -> pd.DataFrame:
    rows = []
    for p in picks:
        conf = json.loads(p["conf"])
        for wname, (s, e) in windows.items():
            for a, md in mds_full.items():
                sd = _sides(defs_full, md, p["regime"], p["mode"])
                out = _eval(cfg_full, md, conf, sd, s, e)
                out.update(strategy=p["strategy"], label=p["label"], key=p["key"], asset=a, window=wname)
                rows.append(out)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
def run_best(cfg: dict) -> dict:
    t0 = time.time()
    R: dict = {"config": cfg}
    mds = load_markets(cfg)
    defs = {d["name"]: d for d in regime_definitions(cfg, mds)}
    pers = periods(cfg)
    jobs = build_jobs(cfg)
    log(f"Palmarès : {len(jobs)} stratégies × {len(mds)} actifs × {len(pers)} périodes")
    R["grid"] = grid(cfg, mds, defs, jobs, pers)
    agg = {p: aggregate(R["grid"], p, cfg) for p in pers}
    full, is_, oos = agg["full"], agg["is"], agg["oos"]
    j = full.merge(is_[["strategy", "conf", "score", "cagr_mean", "cagr_min", "ruins_total"]],
                   on=["strategy", "conf"], suffixes=("", "_is")) \
            .merge(oos[["strategy", "conf", "score", "cagr_mean", "cagr_min", "max_dd_worst", "ruins_total"]],
                   on=["strategy", "conf"], suffixes=("", "_oos"))
    # ---- toutes les stratégies sur l'historique complet ---------------------
    log("Historique complet pour toutes les stratégies")
    cfg_full = copy.deepcopy(cfg)
    cfg_full["simulation"]["start"] = None
    mds_full = load_markets(cfg_full)
    defs_full = {d["name"]: d for d in regime_definitions(cfg_full, mds_full)}
    R["grid_hist"] = grid(cfg_full, mds_full, defs_full, jobs, {"hist": (None, None)})
    h = aggregate(R["grid_hist"], "hist", cfg)
    h = h[["strategy", "conf", "cagr_mean", "cagr_min", "max_dd_worst", "ruins_total"] +
          [c for c in h.columns if c.startswith("cagr ")]]
    h.columns = ["strategy", "conf"] + [f"{c}_hist" for c in h.columns[2:]]
    j = j.merge(h, on=["strategy", "conf"], how="left")
    R["table"] = j
    R["survivors"] = j[(j["ruins_total"] == 0) & (j["ruins_total_hist"] == 0)]         .sort_values("cagr_mean", ascending=False).reset_index(drop=True)
    R["raw_top"] = j.sort_values("cagr_mean", ascending=False).reset_index(drop=True)
    R["robust_top"] = j.sort_values(["score_is", "cagr_mean_is"], ascending=False).reset_index(drop=True)
    # meilleur par famille de stratégie
    R["by_strategy"] = j.sort_values("cagr_mean", ascending=False).groupby("strategy").head(1).reset_index(drop=True)
    R["by_strategy_robust"] = j[j["ruins_total"] == 0].sort_values("score", ascending=False) \
        .groupby("strategy").head(1).reset_index(drop=True)

    # ---- sélection pour les contrôles --------------------------------------
    # Pour chaque famille (aucun filtre, long filtré / bascule par régime) : la meilleure
    # brute (CAGR moyen) et la meilleure robuste (sans ruine, score de robustesse).
    picks, seen = [], set()
    order = [ALWAYS] + [strategy_name(r, m) for r in cfg["best"]["regimes"] for m in ("long", "switch")]
    for st in order:
        g = j[j["strategy"] == st]
        if g.empty:
            continue
        cand = [(g.sort_values("cagr_mean", ascending=False).iloc[0], "brut")]
        ok = g[g["ruins_total"] == 0]
        if len(ok):
            cand.append((ok.sort_values("score", ascending=False).iloc[0], "robuste"))
        sv = R["survivors"][R["survivors"]["strategy"] == st]
        if len(sv):
            cand.append((sv.iloc[0], "survivant"))
        for r, tag in cand:
            key = (r["strategy"], r["conf"])
            if key in seen:
                continue
            seen.add(key)
            picks.append({"strategy": r["strategy"], "conf": r["conf"], "label": r["label"], "regime": r["regime"],
                          "mode": r["mode"], "source": tag, "key": f"#{len(picks) + 1}"})
    R["picks"] = pd.DataFrame(picks)

    log("Contrôles : sensibilité à la date de départ et fenêtres hors période")
    sd = cfg["best"]["start_dates"]
    R["start_sens"] = start_sensitivity(cfg_full, mds_full, defs_full, picks, sd["first"], sd["last"])
    sim_start = cfg["simulation"].get("start")
    windows = {"Historique complet (2017/2020 →)": (None, None),
               "2022 complet → aujourd'hui": ("2022-01-01", None)}
    if sim_start:
        windows["Avant la période choisie (→ " + str(sim_start)[:10] + ")"] = (None, str(sim_start))
    R["out_period"] = out_of_period(cfg_full, mds_full, defs_full, picks, windows)

    # ---- courbes ------------------------------------------------------------
    log("Courbes de capital")
    curves = {}
    for a, md in mds.items():
        dfc = {}
        for p in picks[:6] + [x for x in picks if x["source"] == "robuste"][:3]:
            conf = json.loads(p["conf"])
            r = run(md, conf, cfg, reinject=False, sides=_sides(defs, md, p["regime"], p["mode"]))
            dfc[f"{p['key']} {p['strategy']} — {p['label']}"] = r.equity.resample("1D").last()
        px = md.df["close"].loc[md.start:]
        dfc["Buy & hold"] = (cfg["simulation"]["initial_capital"] * px / px.iloc[0]).resample("1D").last()
        curves[a] = pd.DataFrame(dfc)
    R["curves"] = curves

    R["elapsed_s"] = time.time() - t0
    log(f"Terminé en {R['elapsed_s']:.0f} s")
    out = resolve(cfg["runtime"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(R, out / "best_results.pkl")
    for k in ("grid", "grid_hist", "table", "survivors", "picks", "start_sens", "out_period"):
        R[k].to_csv(out / f"best_{k}.csv", index=False)
    return R


def load_best(cfg: dict) -> dict:
    return pd.read_pickle(resolve(cfg["runtime"]["results_dir"]) / "best_results.pkl")
