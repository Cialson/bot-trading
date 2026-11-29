"""Analyse « bot actif seulement en période haussière ».

Deux modes complémentaires :
- fenêtres macro indépendantes : on démarre avec un capital neuf au début de
  chaque phase haussière et on coupe (fermeture au marché) à la fin ;
- simulation continue avec masque de régime : le capital reste en cash quand le
  bot est coupé (pour les indicateurs temps réel, qui s'allument et s'éteignent
  plusieurs fois par an).
Référence de comparaison : détenir le spot exactement sur les mêmes périodes.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import regimes as rg
from .backtest import conf_id, label, make_conf, run, venue_params
from .config import resolve
from .experiments import load_markets, log
from .ladder import absorbable_drop
from .metrics import cagr, compute_metrics, max_drawdown, score


# --------------------------------------------------------------------------- #
# Définitions de régime -> séries journalières par actif
# --------------------------------------------------------------------------- #
def regime_definitions(cfg: dict, mds: dict) -> list[dict]:
    """Liste de {name, family, causal, daily: {asset: Series}}."""
    rc = cfg["regimes"]
    defs = []
    for din in rc["delays_in_days"]:
        for dout in rc["delays_out_days"]:
            per = rg.macro_bull_periods(cfg, din, dout)
            defs.append({"name": f"Macro +{din}j / +{dout}j", "family": "macro", "delay_in": din, "delay_out": dout,
                         "causal": False, "periods": per,
                         "daily": {a: rg.periods_to_daily(per, md.d1.index).astype(float) for a, md in mds.items()}})
    th = rc["zigzag_threshold"]
    defs.append({"name": f"Zigzag {th:.0%} (parfait)", "family": "zigzag", "causal": False,
                 "daily": {a: rg.periods_to_daily(rg.zigzag_bull_periods(md.d1["close"], th), md.d1.index).astype(float)
                           for a, md in mds.items()}})
    btc = mds.get("BTC")
    for spec in rc["indicators"]:
        for src in rc["indicator_sources"]:
            if src == "BTC" and btc is None:
                continue
            daily = {}
            for a, md in mds.items():
                base = btc if src == "BTC" else md
                s = rg.indicator_daily(base.d1, spec)
                daily[a] = s.reindex(md.d1.index)
            defs.append({"name": f"{spec['name']} [{'BTC' if src == 'BTC' else 'actif'}]", "family": "indicateur",
                         "spec": spec, "source": src, "causal": True, "daily": daily})
    return defs


def masks_for(defn: dict, mds: dict) -> dict:
    return {a: rg.to_mask(defn["daily"][a], md.index, causal=defn["causal"]) for a, md in mds.items()}


def spot_timed(md, mask: np.ndarray, i0: int, cost: float = 0.001) -> tuple[float, float, float]:
    """Spot détenu quand mask est vrai (cash sinon). -> (rendement, CAGR, DD max)."""
    c = md.df["close"].to_numpy()
    r = np.r_[0.0, c[1:] / c[:-1] - 1.0]
    m = mask.astype(float)
    held = m                                   # bougie t détenue si le bot est actif sur t (décidé à son ouverture)
    sw = np.abs(np.diff(np.r_[0.0, held]))
    eq = np.cumprod((1 + r * held) * (1 - cost * sw))[i0:]
    eq = eq / eq[0]
    days = (md.index[-1] - md.index[i0]) / pd.Timedelta("1D")
    return float(eq[-1] - 1), cagr(1.0, float(eq[-1]), days), max_drawdown(eq)


# --------------------------------------------------------------------------- #
def _lev_grid(cfg, base):
    return [make_conf(base, leverage=L, n_tranches=N)
            for L in cfg["variants"]["leverages"] for N in cfg["variants"]["n_tranches"]]


def continuous_runs(cfg, mds, defs, confs, exit_mode) -> pd.DataFrame:
    jobs = []
    for d in defs:
        masks = masks_for(d, mds)
        for a, md in mds.items():
            for conf in confs:
                jobs.append((d, a, md, masks[a], conf))

    def one(job):
        d, a, md, mask, conf = job
        r = run(md, conf, cfg, reinject=False, active=mask, regime_exit=exit_mode)
        m = compute_metrics(r, md.df["close"])
        rr = run(md, conf, cfg, reinject=True, active=mask, regime_exit=exit_mode)
        ru = rr.cycles[rr.cycles["exit_type"] == 3]
        i0 = int(md.index.searchsorted(md.start))
        sp_ret, sp_cagr, sp_dd = spot_timed(md, mask, i0)
        return {"regime": d["name"], "family": d["family"], "asset": a, "label": label(conf), "conf": conf_id(conf),
                "leverage": conf["leverage"], "n_tranches": conf["n_tranches"], "exit_mode": exit_mode,
                "cagr": m["cagr"], "max_dd": m["max_dd"], "sharpe": m["sharpe"], "calmar": m["calmar"],
                "n_ruins": m["n_ruins"], "n_ruins_reinject": int(len(ru)),
                "ruin_dates_reinject": ", ".join(ru["end"].dt.strftime("%Y-%m-%d")),
                "n_cycles": m["n_cycles"], "regime_cuts": int((r.cycles["exit_type"] == 5).sum()) if len(r.cycles) else 0,
                "active_share": float(mask[i0:].mean()), "time_in_position": m["time_in_position"],
                "funding": m["funding"], "fees": m["fees"],
                "spot_cagr": sp_cagr, "spot_max_dd": sp_dd, "bh_cagr": m["bh_cagr"]}

    with ThreadPoolExecutor() as ex:
        return pd.DataFrame(list(ex.map(one, jobs)))


def window_runs(cfg, mds, defs, confs) -> pd.DataFrame:
    """Chaque phase haussière macro jouée indépendamment, capital neuf, coupure à la fin."""
    jobs = []
    for d in defs:
        for wi, (s, e) in enumerate(d["periods"]):
            for a, md in mds.items():
                s_eff = max(s, md.start)
                e_eff = min(e, md.index[-1])
                if e_eff - s_eff < pd.Timedelta(days=60):
                    continue
                for conf in confs:
                    jobs.append((d, wi, s_eff, e_eff, a, md, conf))

    def one(job):
        d, wi, s, e, a, md, conf = job
        e_s = (e - pd.Timedelta("1h"))
        r = run(md, conf, cfg, start=s, end=e_s, reinject=False)
        rr = run(md, conf, cfg, start=s, end=e_s, reinject=True)
        ru = rr.cycles[rr.cycles["exit_type"] == 3]
        px = md.df.loc[s:e_s]
        cy = r.cycles
        return {"regime": d["name"], "delay_in": d["delay_in"], "delay_out": d["delay_out"], "window": wi + 1,
                "start": s, "end": e, "asset": a, "label": label(conf), "conf": conf_id(conf),
                "leverage": conf["leverage"], "n_tranches": conf["n_tranches"],
                "trigger": json.dumps(conf["trigger"], sort_keys=True), "tp": json.dumps(conf["tp"], sort_keys=True),
                "return": float(r.equity.iloc[-1] / r.capital0 - 1),
                "cagr": cagr(r.capital0, float(r.equity.iloc[-1]), (e - s) / pd.Timedelta("1D")),
                "max_dd": max_drawdown(np.r_[r.capital0, r.equity.to_numpy()]),
                "ruined": bool(len(ru) > 0), "n_ruins_reinject": int(len(ru)),
                "ruin_dates": ", ".join(ru["end"].dt.strftime("%Y-%m-%d")),
                "n_cycles": len(cy), "max_tranches": int(cy["filled"].max()) if len(cy) else 0,
                "last_cycle_ret": float(cy["ret"].iloc[-1]) if len(cy) else 0.0,
                "spot_return": float(px["close"].iloc[-1] / px["open"].iloc[0] - 1),
                "spot_max_dd": float((px["low"] / px["high"].cummax() - 1).min()),
                "worst_cycle_mae": float(cy["mae"].min()) if len(cy) else 0.0}

    with ThreadPoolExecutor() as ex:
        return pd.DataFrame(list(ex.map(one, jobs)))


def rank_windows(df: pd.DataFrame, window: int, cfg: dict) -> pd.DataFrame:
    """Classement agrégé sur les actifs d'une fenêtre (score de robustesse : Calmar min − ruines)."""
    pen = cfg["selection"]["ruin_penalty"]
    rows = []
    for cid, g in df[df["window"] == window].groupby("conf", sort=False):
        recs = [{"calmar": (r["cagr"] / abs(r["max_dd"])) if r["max_dd"] < 0 else 10.0,
                 "n_ruins": r["n_ruins_reinject"], "n_ruins_reinject": r["n_ruins_reinject"]} for _, r in g.iterrows()]
        rows.append({"conf": cid, "label": g["label"].iloc[0], "score": score(recs, pen),
                     "return_mean": g["return"].mean(), "return_min": g["return"].min(),
                     "max_dd_worst": g["max_dd"].min(), "ruins": int(g["n_ruins_reinject"].sum()),
                     "spot_return_mean": g["spot_return"].mean()})
    return pd.DataFrame(rows).sort_values(["score", "return_mean"], ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Aperçu du short miroir en période baissière
# --------------------------------------------------------------------------- #
def short_absorbable_rise(L: float, N: int, mmr: float, safety: float) -> float:
    """Échelle miroir en short : liq = (produit_ventes + marge) / (qté × (1 + MMR)),
    tranche k+1 à liq_k × (1 − marge de sécurité). -> hausse absorbable."""
    m = 1.0 / N
    p, proceeds, qty, liq = 1.0, 0.0, 0.0, 1.0
    for k in range(1, N + 1):
        q = L * m / p
        proceeds += L * m
        qty += q
        liq = (proceeds + k * m) / (qty * (1 + mmr))
        p = liq * (1 - safety)
    return liq - 1.0


def short_preview(cfg: dict, mds: dict, bear_daily: dict, regime_name: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fréquence à laquelle la pire hausse ultérieure (dans la période baissière,
    sur l'horizon H) dépasse la hausse absorbable d'une échelle short miroir."""
    (ml, ms), s = venue_params(cfg["costs"])[0], cfg["reference"]["safety_margin"]
    th = [{"leverage": L, "n_tranches": N, "rise": short_absorbable_rise(L, N, ms, s),
           "drop_long": absorbable_drop(float(L), N, ml, s)}
          for L in cfg["variants"]["leverages"] for N in cfg["variants"]["n_tranches"]]
    rows, rallies = [], []
    for a, md in mds.items():
        d1 = md.d1_sim
        bear = bear_daily[a].reindex(d1.index).fillna(0) > 0.5
        for (ps, pe) in rg.daily_periods(bear.astype(float)):
            seg = d1.loc[ps:pe - pd.Timedelta("1D")]
            if len(seg) < 30:
                continue
            run_min = seg["low"].cummin()
            rallies.append({"asset": a, "regime": regime_name, "start": ps, "end": pe, "days": len(seg),
                            "return": float(seg["close"].iloc[-1] / seg["open"].iloc[0] - 1),
                            "max_rally": float((seg["high"] / run_min - 1).max()),
                            "max_rise_from_start": float(seg["high"].max() / seg["open"].iloc[0] - 1)})
        for hm in cfg["regimes"]["short_preview_horizons_months"]:
            H = int(round(hm * 30.44))
            hi = d1["high"].to_numpy()
            cl = d1["close"].to_numpy()
            bm = bear.to_numpy()
            fut = np.full(len(cl), np.nan)
            for i in np.where(bm)[0]:
                j = i + 1
                k = min(len(cl), i + 1 + H)
                # la fenêtre s'arrête à la fin de la période baissière (le bot est coupé)
                stop = j
                while stop < k and bm[stop]:
                    stop += 1
                if stop > j:
                    fut[i] = hi[j:stop].max() / cl[i] - 1
            v = pd.Series(fut, index=d1.index).dropna()
            for t in th:
                rows.append({"asset": a, "regime": regime_name, "horizon_m": hm, "leverage": t["leverage"],
                             "n_tranches": t["n_tranches"], "short_rise_threshold": t["rise"],
                             "long_drop_threshold": t["drop_long"], "freq": float((v >= t["rise"]).mean()) if len(v) else np.nan,
                             "n_days": len(v)})
    return pd.DataFrame(rows), pd.DataFrame(rallies)


# --------------------------------------------------------------------------- #
def run_bull(cfg: dict) -> dict:
    t0 = time.time()
    R: dict = {"config": cfg}
    mds = load_markets(cfg)
    rc = cfg["regimes"]
    ref = cfg["reference"]
    defs = regime_definitions(cfg, mds)
    R["regime_names"] = [d["name"] for d in defs]
    R["daily_regimes"] = {d["name"]: d["daily"] for d in defs}
    R["macro_periods"] = rg.macro_bull_periods(cfg)
    R["btc_daily"] = mds["BTC"].d1_sim[["open", "high", "low", "close"]] if "BTC" in mds else None

    # ---- évaluation des indicateurs ----------------------------------------
    log("Évaluation des indicateurs de régime")
    ev = []
    for d in defs:
        if d["family"] == "macro" and (d["delay_in"], d["delay_out"]) != (0, 0):
            continue
        for a, md in mds.items():
            sig = d["daily"][a].reindex(md.d1_sim.index)
            ev.append(rg.evaluate_indicator(sig, md.d1_sim, R["macro_periods"], d["name"], a))
    R["indicator_eval"] = pd.DataFrame(ev)

    # ---- fenêtres macro indépendantes -----------------------------------------
    macro_defs = [d for d in defs if d["family"] == "macro"]
    macro0 = [d for d in macro_defs if (d["delay_in"], d["delay_out"]) == (0, 0)]
    var = cfg["variants"]
    log("Fenêtres macro : levier × tranches × retards")
    R["win_levn"] = window_runs(cfg, mds, macro_defs, _lev_grid(cfg, ref))
    log("Fenêtres macro : déclencheurs et TP (x5 N10 et x3 N20)")
    dims = []
    for base in (ref, make_conf(ref, leverage=3, n_tranches=20)):
        dims += [make_conf(base, trigger=t) for t in var["triggers"]]
        dims += [make_conf(base, tp=p) for p in var["tps"]]
    R["win_dims"] = window_runs(cfg, mds, macro0, dims)
    # Sélection sur l'avant-dernière phase haussière complète, test sur la dernière.
    pool = pd.concat([R["win_levn"][R["win_levn"]["regime"] == macro0[0]["name"]], R["win_dims"]])
    wins = sorted(pool["window"].unique())
    full_wins = [w for w in wins if pool[pool["window"] == w]["asset"].nunique() >= 2
                 and (pool[pool["window"] == w]["end"].iloc[0] - pool[pool["window"] == w]["start"].iloc[0]).days > 365]
    if len(full_wins) >= 2:
        R["train_window"], R["test_window"] = full_wins[-2], full_wins[-1]
    else:   # une seule phase haussière complète dans la période : pas de séparation sélection / test
        R["train_window"] = R["test_window"] = (full_wins or wins)[-1]
    R["win_rank_w1"] = rank_windows(pool, R["train_window"], cfg)
    R["win_rank_w2"] = rank_windows(pool, R["test_window"], cfg)

    # ---- simulation continue avec masque -----------------------------------
    log(f"Simulation continue avec masque ({len(defs)} régimes × 12 configs × {len(mds)} actifs)")
    cont = [continuous_runs(cfg, mds, defs, _lev_grid(cfg, ref), rc["exit_mode"])]
    other = "finish" if rc["exit_mode"] == "close" else "close"
    main_defs = macro0 + [d for d in defs if d["family"] != "macro"]
    cont.append(continuous_runs(cfg, mds, main_defs, _lev_grid(cfg, ref), other))
    R["continuous"] = pd.concat(cont, ignore_index=True)
    # baseline sans filtre (rappel du premier rapport)
    base = []
    for a, md in mds.items():
        for conf in _lev_grid(cfg, ref):
            rr = run(md, conf, cfg, reinject=True)
            base.append({"asset": a, "leverage": conf["leverage"], "n_tranches": conf["n_tranches"],
                         "n_ruins_reinject": int((rr.cycles["exit_type"] == 3).sum())})
    R["baseline_ruins"] = pd.DataFrame(base)

    # ---- courbes : référence x5 N10 et x3 N20 sous quelques régimes ----------
    log("Courbes de capital")
    curves = {}
    pick = [macro0[0]["name"], "SMA 200 j [BTC]", "SMA 200 j [actif]", "EMA 21 sem. [BTC]"]
    for a, md in mds.items():
        dfc = {}
        for nm in pick:
            d = next(x for x in defs if x["name"] == nm)
            mask = rg.to_mask(d["daily"][a], md.index, causal=d["causal"])
            for L, N in ((5, 10), (3, 20)):
                r = run(md, make_conf(ref, leverage=L, n_tranches=N), cfg, reinject=False, active=mask,
                        regime_exit=rc["exit_mode"])
                dfc[f"x{L} N{N} — {nm}"] = r.equity.resample("1D").last()
        px = md.df["close"].resample("1D").last()
        first = next(iter(dfc.values())).index[0]
        dfc["Buy & hold"] = cfg["simulation"]["initial_capital"] * px.loc[first:] / px.loc[first:].iloc[0]
        curves[a] = pd.DataFrame(dfc)
    R["curves"] = curves

    # ---- aperçu short -----------------------------------------------------------
    log("Aperçu du short miroir en période baissière")
    prev, ral = [], []
    for nm in (macro0[0]["name"], "SMA 200 j [BTC]", "EMA 21 sem. [BTC]"):
        d = next(x for x in defs if x["name"] == nm)
        bear = {a: 1.0 - s.fillna(1.0) for a, s in d["daily"].items()}
        p, r_ = short_preview(cfg, mds, bear, nm)
        prev.append(p)
        ral.append(r_)
    R["short_preview"] = pd.concat(prev, ignore_index=True)
    R["bear_rallies"] = pd.concat(ral, ignore_index=True)

    R["elapsed_s"] = time.time() - t0
    log(f"Terminé en {R['elapsed_s']:.0f} s")
    out = resolve(cfg["runtime"]["results_dir"])
    out.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(R, out / "bull_results.pkl")
    for k in ("indicator_eval", "win_levn", "win_dims", "continuous", "short_preview", "bear_rallies",
              "win_rank_w1", "win_rank_w2"):
        R[k].to_csv(out / f"bull_{k}.csv", index=False)
    return R


def load_bull(cfg: dict) -> dict:
    return pd.read_pickle(resolve(cfg["runtime"]["results_dir"]) / "bull_results.pkl")
