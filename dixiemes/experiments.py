"""Plan d'expériences : étapes 1/2/3, validation hors échantillon, walk-forward."""
from __future__ import annotations

import itertools
import json
import time

import numpy as np
import pandas as pd

from .backtest import conf_id, label, make_conf, run, run_grid
from .metrics import compute_metrics, score
from .signals import load_market


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_markets(cfg: dict, tf: str | None = None) -> dict:
    return {a: load_market(cfg, a, tf) for a in cfg["data"]["assets"]}


def periods(cfg: dict) -> dict:
    v = cfg["validation"]
    return {"full": (None, None), "is": (None, v["in_sample_end"]), "oos": (v["out_sample_start"], None)}


def evaluate(mds, confs, cfg, dimension, pers=None, with_ruins=True) -> pd.DataFrame:
    pers = pers or periods(cfg)
    frames = []
    for pname, (s, e) in pers.items():
        df = run_grid(mds, confs, cfg, s, e, with_ruins=with_ruins)
        df["period"] = pname
        df["dimension"] = dimension
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def rank(df: pd.DataFrame, period: str, cfg: dict) -> pd.DataFrame:
    """Classement agrégé sur les actifs pour une période."""
    pen = cfg["selection"]["ruin_penalty"]
    rows = []
    for cid, g in df[df["period"] == period].groupby("conf", sort=False):
        recs = g.to_dict("records")
        rows.append({
            "conf": cid, "label": g["label"].iloc[0],
            "score": score(recs, pen, cfg["selection"].get("aggregate", "min")),
            "cagr_mean": g["cagr"].mean(), "cagr_min": g["cagr"].min(),
            "max_dd_worst": g["max_dd"].min(), "sharpe_mean": g["sharpe"].mean(),
            "calmar_median": g["calmar"].replace(np.inf, np.nan).median(),
            "ruins_total": int(g.get("n_ruins_reinject", g["n_ruins"]).sum()),
            "cycles_per_month": g["cycles_per_month"].mean(),
        })
    out = pd.DataFrame(rows)
    return out.sort_values(["score", "cagr_mean"], ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
def stage1(mds, cfg) -> pd.DataFrame:
    log("Étape 1 : configuration de référence")
    return evaluate(mds, [cfg["reference"]], cfg, "reference")


def _dimension(mds, cfg, dim, confs, tag) -> tuple[pd.DataFrame, list]:
    log(f"Étape {tag} : dimension {dim} ({len(confs)} variantes)")
    df = evaluate(mds, confs, cfg, dim)
    df["stage"] = tag
    r = rank(df, "is", cfg)          # sélection sur la période d'optimisation uniquement
    top = [json.loads(c) for c in r["conf"].head(cfg["combine"]["top_k"])]
    if dim == "trigger":
        return df, [c["trigger"] for c in top]
    if dim == "tp":
        return df, [c["tp"] for c in top]
    return df, [(c["leverage"], c["n_tranches"]) for c in top]


def stage2(mds, cfg) -> tuple[pd.DataFrame, dict, dict]:
    """Une dimension à la fois autour de la référence.

    Retourne (résultats, meilleures options, ancre utilisée pour l'étape 2 bis).
    """
    ref, var = cfg["reference"], cfg["variants"]
    frames, best = [], {}
    df, best["lev_n"] = _dimension(mds, cfg, "lev_n", [make_conf(ref, leverage=L, n_tranches=N)
                                   for L in var["leverages"] for N in var["n_tranches"]], "2")
    frames.append(df)
    for dim, key, opts in (("trigger", "trigger", var["triggers"]), ("tp", "tp", var["tps"])):
        df, best[dim] = _dimension(mds, cfg, dim, [make_conf(ref, **{key: o}) for o in opts], "2")
        frames.append(df)
    anchor = ref
    if cfg["combine"].get("reanchor_on_best_lev_n"):
        L, N = best["lev_n"][0]
        anchor = make_conf(ref, leverage=L, n_tranches=N)
        if (L, N) != (ref["leverage"], ref["n_tranches"]):
            for dim, key, opts in (("trigger", "trigger", var["triggers"]), ("tp", "tp", var["tps"])):
                df, best[dim] = _dimension(mds, cfg, dim, [make_conf(anchor, **{key: o}) for o in opts], "2bis")
                frames.append(df)
    return pd.concat(frames, ignore_index=True), best, anchor


def stage3(mds, cfg, best: dict) -> pd.DataFrame:
    ref = cfg["reference"]
    confs = [make_conf(ref, trigger=t, tp=p, leverage=L, n_tranches=N)
             for t, p, (L, N) in itertools.product(best["trigger"], best["tp"], best["lev_n"])]
    log(f"Étape 3 : {len(confs)} combinaisons")
    return evaluate(mds, confs, cfg, "combo")


# --------------------------------------------------------------------------- #
def collapse_table(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Compare IS et OOS pour chaque configuration × actif et signale les effondrements."""
    rules = cfg["validation"]["collapse_rules"]
    cols = ["cagr", "sharpe", "max_dd", "n_ruins", "n_ruins_reinject", "calmar"]
    is_ = df[df["period"] == "is"].set_index(["conf", "asset"])
    oos = df[df["period"] == "oos"].set_index(["conf", "asset"])
    j = is_[["label", "dimension"] + cols].join(oos[cols], lsuffix="_is", rsuffix="_oos", how="inner")
    flags = []
    for _, r in j.iterrows():
        f = []
        if rules.get("oos_return_negative") and r["cagr_is"] > 0 and r["cagr_oos"] < 0:
            f.append("rendement OOS négatif")
        if r["sharpe_is"] > 0 and r["sharpe_oos"] < rules["sharpe_ratio_min"] * r["sharpe_is"]:
            f.append("Sharpe OOS < {:.0%} IS".format(rules["sharpe_ratio_min"]))
        if r["n_ruins_reinject_is"] == 0 and r["n_ruins_reinject_oos"] > 0:
            f.append("ruine OOS seulement")
        flags.append("; ".join(f))
    j["flags"] = flags
    j["collapsed"] = j["flags"] != ""
    return j.reset_index()


def walk_forward(mds, confs: list[dict], cfg: dict, fixed: dict[str, dict]) -> dict:
    """Fenêtres glissantes : sélection sur l'apprentissage, test sur la fenêtre suivante.

    `fixed` : configurations évaluées sans resélection (référence, meilleure IS)
    pour comparaison. Les capitaux de test sont chaînés d'une fenêtre à l'autre.
    """
    wf = cfg["validation"]["walk_forward"]
    pen = cfg["selection"]["ruin_penalty"]
    cap0 = cfg["simulation"]["initial_capital"]
    first = min(md.start for md in mds.values())
    last = max(md.index[-1] for md in mds.values())
    t0 = pd.Timestamp(first.year, first.month, 1, tz="UTC") + pd.offsets.MonthBegin(1)
    windows = []
    while True:
        tr_end = t0 + pd.DateOffset(months=wf["train_months"])
        te_end = tr_end + pd.DateOffset(months=wf["test_months"])
        if tr_end >= last - pd.Timedelta(days=30):
            break
        windows.append((t0, tr_end, min(te_end, last)))
        t0 = t0 + pd.DateOffset(months=wf["step_months"])
    chain = {name: {a: cap0 for a in mds} for name in ["walk_forward", *fixed]}
    curves = {name: {a: [] for a in mds} for name in chain}
    rows = []
    for (s, tr_end, te_end) in windows:
        avail = {a: md for a, md in mds.items()
                 if md.start <= tr_end - pd.DateOffset(months=12)}
        if not avail:
            continue
        tr_end_s = (tr_end - pd.Timedelta("1h")).strftime("%Y-%m-%d %H:%M")
        te_end_s = (te_end - pd.Timedelta("1h")).strftime("%Y-%m-%d %H:%M")
        train = run_grid(avail, confs, cfg, s, tr_end_s, with_ruins=True)
        train["period"] = "train"
        rk = rank(train, "train", cfg)
        best = json.loads(rk["conf"].iloc[0])
        log(f"  WF {s:%Y-%m} -> {tr_end:%Y-%m} | test -> {te_end:%Y-%m} : {label(best)}")
        candidates = {"walk_forward": best, **fixed}
        test_recs = []
        for name, conf in candidates.items():
            for a, md in avail.items():
                if md.index[-1] < tr_end:
                    continue
                r = run(md, conf, cfg, tr_end, te_end_s, reinject=False, capital0=chain[name][a])
                if len(r.equity) == 0:
                    continue
                if chain[name][a] <= 0:
                    met = {"total_return": 0.0, "n_ruins": 0, "max_dd": 0.0, "cagr": 0.0, "sharpe": 0.0,
                           "calmar": 0.0}
                else:
                    met = compute_metrics(r, md.df["close"])
                chain[name][a] = float(r.equity.iloc[-1]) if chain[name][a] > 0 else 0.0
                curves[name][a].append(r.equity.resample("1D").last())
                rows.append({"window_start": s, "train_end": tr_end, "test_end": te_end, "strategy": name,
                             "asset": a, "label": label(conf), "train_score": float(rk["score"].iloc[0]),
                             "test_return": met["total_return"], "test_max_dd": met["max_dd"],
                             "test_ruins": met["n_ruins"], "equity_end": chain[name][a]})
                test_recs.append(met)
    curves = {n: {a: (pd.concat(v) if v else pd.Series(dtype=float)) for a, v in d.items()}
              for n, d in curves.items()}
    return {"windows": pd.DataFrame(rows), "curves": curves}


def sensitivity_15m(cfg: dict, confs: list[dict]) -> pd.DataFrame:
    """Même configuration simulée en 15 min vs 1 h (ambiguïté intra-bougie)."""
    frames = []
    for tf in ("1h", "15m"):
        mds = load_markets(cfg, tf)
        df = run_grid(mds, confs, cfg, with_ruins=True)
        df["tf"] = tf
        frames.append(df)
        del mds
    return pd.concat(frames, ignore_index=True)
