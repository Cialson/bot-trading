"""Bascule long / short selon le régime de marché.

Régime haussier -> échelle long ; régime baissier -> échelle short miroir.
À chaque changement de régime, le cycle ouvert est fermé au marché et le cycle
du sens opposé peut s'ouvrir dès la bougie suivante.

Modes comparés pour chaque définition de régime :
  long   : long en haussier, coupé en baissier ;
  short  : short en baissier, coupé en haussier ;
  switch : bascule long <-> short.
Références : buy & hold spot, spot détenu en haussier (cash sinon), position
1x long/short simple (perp, funding inclus), échelle long sans filtre.
"""
from __future__ import annotations

import itertools
import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import regimes as rg
from .backtest import conf_id, label, make_conf, run, side_conf, venue_params
from .bull import regime_definitions
from .config import resolve
from .experiments import load_markets, log, periods
from .ladder import absorbable_move
from .metrics import cagr, compute_metrics, max_drawdown, score

MODES = ("long", "short", "switch")


def side_arrays(defn: dict, md) -> dict[str, np.ndarray]:
    d = defn["daily"][md.asset]
    bull = rg.to_mask(d, md.index, causal=defn["causal"])
    known = rg.to_mask(d.notna().astype(float), md.index, causal=defn["causal"])
    out = {"long": np.where(bull, 1, 0), "short": np.where(known & ~bull, -1, 0),
           "switch": np.where(known, np.where(bull, 1, -1), 0)}
    return {k: v.astype(np.int64) for k, v in out.items()}


def simple_ls(md, sides: np.ndarray, i0: int, i1: int, cost: float = 0.001) -> tuple[float, float, float]:
    """Position perp 1x (long si +1, short si −1, cash si 0), funding inclus. -> (rendement, CAGR, DD)."""
    c = md.df["close"].to_numpy()
    r = np.r_[0.0, c[1:] / c[:-1] - 1.0]
    pos = sides.astype(float)
    sw = np.abs(np.diff(np.r_[0.0, pos]))
    g = (1 + pos * r - pos * md.funding) * (1 - cost * sw)
    eq = np.cumprod(g[i0:i1])
    eq = eq / eq[0]
    days = (md.index[i1 - 1] - md.index[i0]) / pd.Timedelta("1D")
    return float(eq[-1] - 1), cagr(1.0, float(eq[-1]), days), max_drawdown(eq)


def _bounds(md, start, end):
    s = max(pd.Timestamp(start, tz="UTC") if start else md.start, md.start)
    i0 = int(md.index.searchsorted(s))
    i1 = len(md.index) if end is None else int(md.index.searchsorted(pd.Timestamp(end, tz="UTC"), side="right"))
    return i0, i1


def _one(cfg, md, conf, sides, mode, regime, period, start, end, exit_mode="close") -> dict:
    r = run(md, conf, cfg, start, end, reinject=False, sides=sides, regime_exit=exit_mode)
    m = compute_metrics(r, md.df["close"])
    rr = run(md, conf, cfg, start, end, reinject=True, sides=sides, regime_exit=exit_mode)
    cy, ry = r.cycles, rr.cycles
    ru = ry[ry["exit_type"] == 3]
    i0, i1 = _bounds(md, start, end)
    lsr, lsc, lsd = simple_ls(md, sides, i0, i1)
    sc = side_conf(conf, -1)
    return {"regime": regime, "mode": mode, "period": period, "asset": md.asset, "label": label(conf),
            "conf": conf_id(conf), "long_lev": conf["leverage"], "long_n": conf["n_tranches"],
            "short_lev": sc["leverage"], "short_n": sc["n_tranches"],
            "cagr": m["cagr"], "total_return": m["total_return"], "max_dd": m["max_dd"], "sharpe": m["sharpe"],
            "calmar": m["calmar"], "n_ruins": m["n_ruins"], "n_ruins_reinject": int(len(ru)),
            "ruins_long": int((ru["side"] > 0).sum()), "ruins_short": int((ru["side"] < 0).sum()),
            "ruin_dates_reinject": ", ".join(f"{d:%Y-%m-%d}{'L' if s > 0 else 'S'}" for d, s in zip(ru["end"], ru["side"])),
            "pnl_long": float(cy.loc[cy["side"] > 0, "pnl"].sum()) if len(cy) else 0.0,
            "pnl_short": float(cy.loc[cy["side"] < 0, "pnl"].sum()) if len(cy) else 0.0,
            "cycles_long": int((cy["side"] > 0).sum()) if len(cy) else 0,
            "cycles_short": int((cy["side"] < 0).sum()) if len(cy) else 0,
            "regime_cuts": int((cy["exit_type"] == 5).sum()) if len(cy) else 0,
            "funding": m["funding"], "fees": m["fees"], "time_in_position": m["time_in_position"],
            "bh_cagr": m["bh_cagr"], "bh_max_dd": m["bh_max_dd"],
            "ls1x_cagr": lsc, "ls1x_max_dd": lsd}


def grid_runs(cfg, mds, defs, confs, modes, pers, exit_mode="close") -> pd.DataFrame:
    jobs = []
    for d in defs:
        for a, md in mds.items():
            sa = side_arrays(d, md)
            for mode in modes:
                for conf in confs:
                    for pname, (s, e) in pers.items():
                        jobs.append((md, conf, sa[mode], mode, d["name"], pname, s, e))
    with ThreadPoolExecutor() as ex:
        rows = list(ex.map(lambda j: _one(cfg, *j, exit_mode=exit_mode), jobs))
    return pd.DataFrame(rows)


def benchmarks(cfg, mds, defs, pers) -> pd.DataFrame:
    rows = []
    for d in defs:
        for a, md in mds.items():
            sa = side_arrays(d, md)
            for pname, (s, e) in pers.items():
                i0, i1 = _bounds(md, s, e)
                px = md.df["close"].iloc[i0:i1]
                days = (px.index[-1] - px.index[0]) / pd.Timedelta("1D")
                bull = sa["long"] > 0
                c = md.df["close"].to_numpy()
                rr = np.r_[0.0, c[1:] / c[:-1] - 1.0]
                held = bull.astype(float)
                sw = np.abs(np.diff(np.r_[0.0, held]))
                eq = np.cumprod(((1 + rr * held) * (1 - 0.001 * sw))[i0:i1])
                ls_r, ls_c, ls_d = simple_ls(md, sa["switch"], i0, i1)
                rows.append({"regime": d["name"], "asset": a, "period": pname,
                             "bh_cagr": cagr(1.0, float(px.iloc[-1] / px.iloc[0]), days),
                             "bh_max_dd": max_drawdown(px.to_numpy()),
                             "spot_bull_cagr": cagr(1.0, float(eq[-1] / eq[0]), days),
                             "spot_bull_max_dd": max_drawdown(eq),
                             "ls1x_cagr": ls_c, "ls1x_max_dd": ls_d,
                             "bull_share": float(bull[i0:i1].mean()),
                             "switches": int((np.abs(np.diff(sa["switch"][i0:i1])) > 0).sum())})
    return pd.DataFrame(rows)


def rank(df: pd.DataFrame, period: str, cfg: dict, by=("regime", "mode", "conf")) -> pd.DataFrame:
    pen = cfg["selection"]["ruin_penalty"]
    rows = []
    for key, g in df[df["period"] == period].groupby(list(by), sort=False):
        recs = g.to_dict("records")
        rows.append({**dict(zip(by, key)), "label": g["label"].iloc[0],
                     "score": score(recs, pen, cfg["selection"].get("aggregate", "min")),
                     "cagr_mean": g["cagr"].mean(), "cagr_min": g["cagr"].min(), "max_dd_worst": g["max_dd"].min(),
                     "ruins_total": int(g["n_ruins_reinject"].sum()), "ruins_short": int(g["ruins_short"].sum()),
                     "ruins_long": int(g["ruins_long"].sum())})
    return pd.DataFrame(rows).sort_values(["score", "cagr_mean"], ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
def run_switch(cfg: dict) -> dict:
    t0 = time.time()
    R: dict = {"config": cfg}
    mds = load_markets(cfg)
    ref = cfg["reference"]
    sw = cfg.get("switch", {})
    pers = periods(cfg)
    all_defs = regime_definitions(cfg, mds)
    keep_macro = {f"Macro +{a}j / +{b}j" for a, b in sw.get("macro_delays", [[0, 0], [30, 30], [90, 90]])}
    defs = [d for d in all_defs if (d["family"] == "macro" and d["name"] in keep_macro)
            or d["family"] in ("zigzag", "indicateur")]
    main_names = sw.get("main_regimes", ["SMA 200 j [BTC]", "EMA 21 sem. [BTC]", "Macro +30j / +30j"])
    main_defs = [d for d in defs if d["name"] in main_names]
    R["regime_names"] = [d["name"] for d in defs]
    R["main_regimes"] = [d["name"] for d in main_defs]
    R["data_range"] = {a: (str(md.start), str(md.index[-1])) for a, md in mds.items()}
    Ls, Ns = cfg["variants"]["leverages"], cfg["variants"]["n_tranches"]
    sym = [make_conf(ref, leverage=L, n_tranches=N) for L in Ls for N in Ns]

    # seuils
    (ml, ms), sm = venue_params(cfg["costs"])[0], ref["safety_margin"]
    R["thresholds"] = pd.DataFrame([{"leverage": L, "n_tranches": N,
                                     "long_drop": absorbable_move(float(L), N, ml, sm, 1),
                                     "short_rise": absorbable_move(float(L), N, ms, sm, -1)} for L in Ls for N in Ns])

    log(f"Bascule : grille symétrique ({len(defs)} régimes × 3 modes × {len(sym)} configs × {len(mds)} actifs × 3 périodes)")
    R["sym"] = grid_runs(cfg, mds, defs, sym, MODES, pers)
    log("Références (spot, 1x long/short)")
    R["bench"] = benchmarks(cfg, mds, defs, pers)
    base = []
    for a, md in mds.items():
        for conf in sym:
            for pname, (s, e) in pers.items():
                base.append(_one(cfg, md, conf, np.ones(len(md.index), dtype=np.int64), "long", "Aucun filtre",
                                 pname, s, e))
    R["nofilter"] = pd.DataFrame(base)

    log(f"Bascule : grille asymétrique long × short ({len(main_defs)} régimes × {len(sym) ** 2} combinaisons)")
    asym = [make_conf(ref, leverage=L, n_tranches=N, short={"leverage": Ls_, "n_tranches": Ns_})
            for (L, N), (Ls_, Ns_) in itertools.product([(L, N) for L in Ls for N in Ns], repeat=2)]
    R["asym"] = grid_runs(cfg, mds, main_defs, asym, ("switch",), pers)

    log("Bascule : déclencheurs et TP du short")
    var = cfg["variants"]
    dims = []
    for sl, sn in ((3, 20), (5, 10)):
        for t in var["triggers"]:
            dims.append(make_conf(ref, leverage=3, n_tranches=20, short={"leverage": sl, "n_tranches": sn, "trigger": t}))
        for p in var["tps"]:
            dims.append(make_conf(ref, leverage=3, n_tranches=20, short={"leverage": sl, "n_tranches": sn, "tp": p}))
    R["short_dims"] = grid_runs(cfg, mds, main_defs[:1], dims, ("short",), pers)

    log("Variante : laisser le cycle se terminer à la bascule")
    R["finish"] = grid_runs(cfg, mds, main_defs, sym, ("switch",), {"full": pers["full"]}, exit_mode="finish")

    # ---- sélection sur l'IS, vérification OOS --------------------------------
    R["rank_asym_is"] = rank(R["asym"], "is", cfg)
    R["rank_asym_oos"] = rank(R["asym"], "oos", cfg)
    R["rank_asym_full"] = rank(R["asym"], "full", cfg)
    best = json.loads(R["rank_asym_is"]["conf"].iloc[0])
    best_regime = R["rank_asym_is"]["regime"].iloc[0]
    R["best_conf"], R["best_regime"] = best, best_regime
    sym_x3 = make_conf(ref, leverage=3, n_tranches=20)

    # ---- courbes + ruines ------------------------------------------------------
    log("Courbes de capital et ruines")
    curves, ruins = {}, []
    d_best = next(d for d in defs if d["name"] == best_regime)
    for a, md in mds.items():
        sa = side_arrays(d_best, md)
        dfc = {}
        for name, conf, mode in ((f"Bascule — {label(best)}", best, "switch"),
                                 ("Bascule — x3 N20 symétrique", sym_x3, "switch"),
                                 ("Long seul — x3 N20", sym_x3, "long"),
                                 ("Short seul — x3 N20", sym_x3, "short")):
            r = run(md, conf, cfg, reinject=False, sides=sa[mode])
            dfc[name] = r.equity.resample("1D").last()
        r = run(md, sym_x3, cfg, reinject=False)
        dfc["Long sans filtre — x3 N20"] = r.equity.resample("1D").last()
        i0, i1 = _bounds(md, None, None)
        c = md.df["close"].to_numpy()
        rr = np.r_[0.0, c[1:] / c[:-1] - 1.0]
        pos = sa["switch"].astype(float)
        eq = np.cumprod(((1 + pos * rr - pos * md.funding) * (1 - 0.001 * np.abs(np.diff(np.r_[0.0, pos]))))[i0:i1])
        cap = cfg["simulation"]["initial_capital"]
        idx = md.index[i0:i1]
        dfc["1x long/short simple"] = pd.Series(cap * eq / eq[0], index=idx).resample("1D").last()
        px = md.df["close"].iloc[i0:i1]
        dfc["Buy & hold"] = (cap * px / px.iloc[0]).resample("1D").last()
        curves[a] = pd.DataFrame(dfc)
        for d in main_defs:
            sd = side_arrays(d, md)
            for conf in (best, sym_x3, make_conf(ref)):
                rr_ = run(md, conf, cfg, reinject=True, sides=sd["switch"])
                for _, cyc in rr_.cycles[rr_.cycles["exit_type"] == 3].iterrows():
                    ruins.append({"regime": d["name"], "asset": a, "label": label(conf),
                                  "side": "long" if cyc["side"] > 0 else "short", "cycle_start": cyc["start"],
                                  "ruin_date": cyc["end"], "entry_price": cyc["entry"],
                                  "adverse_move": -cyc["mae"], "tranches": int(cyc["filled"]),
                                  "duration_days": cyc["duration_h"] / 24})
    R["curves"] = curves
    R["ruins"] = pd.DataFrame(ruins)
    R["regime_daily_btc"] = {d["name"]: d["daily"]["BTC"].loc[mds["BTC"].d1_sim.index[0]:] for d in main_defs}
    R["btc_daily"] = mds["BTC"].d1_sim[["close"]]

    R["elapsed_s"] = time.time() - t0
    log(f"Terminé en {R['elapsed_s']:.0f} s")
    out = resolve(cfg["runtime"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(R, out / "switch_results.pkl")
    for k in ("sym", "bench", "asym", "short_dims", "finish", "ruins", "rank_asym_is", "rank_asym_oos", "nofilter"):
        R[k].to_csv(out / f"switch_{k}.csv", index=False)
    return R


def load_switch(cfg: dict) -> dict:
    return pd.read_pickle(resolve(cfg["runtime"]["results_dir"]) / "switch_results.pkl")
