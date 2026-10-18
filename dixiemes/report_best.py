"""Rapport HTML : palmarès des meilleures performances et contrôles de robustesse."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

from .best import ALWAYS, load_best
from .config import resolve
from .report import BH_COLOR, COL_NAMES, CSS, DIVERGING, PCT_COLS, SERIES, fig_html, section, table, tile

FAMILY_COLOR = {"always": SERIES[1], "long": SERIES[0], "switch": SERIES[2]}
FAMILY_NAME = {"always": "Long permanent (aucun filtre)", "long": "Long filtré par un régime",
               "switch": "Bascule long / short"}

for a in ("BTC", "ETH", "SOL"):
    PCT_COLS.update({f"cagr {a}", f"dd {a}"})
for a in ("BTC", "ETH", "SOL"):
    PCT_COLS.add(f"cagr {a}_hist")
PCT_COLS.update({"cagr_mean_hist", "cagr_min_hist", "max_dd_worst_hist"})
PCT_COLS.update({"cagr_mean_is", "cagr_min_is", "cagr_mean_oos", "cagr_min_oos", "max_dd_worst_oos",
                 "share_ruined", "cagr_median", "cagr_worst", "cagr_best"})
COL_NAMES.update({
    "strategy": "Stratégie", "label": "Configuration", "score_is": "Score IS", "cagr_mean_is": "CAGR moy. IS",
    "cagr_min_is": "CAGR min IS", "ruins_total_is": "Ruines IS", "score_oos": "Score OOS",
    "cagr_mean_oos": "CAGR moy. OOS", "cagr_min_oos": "CAGR min OOS", "max_dd_worst_oos": "Pire DD OOS",
    "ruins_total_oos": "Ruines OOS", "key": "Réf.", "source": "Sélection", "window": "Fenêtre",
    "share_ruined": "Départs avec une ruine", "cagr_median": "CAGR médian", "cagr_worst": "CAGR le pire",
    "cagr_best": "CAGR le meilleur", "n_starts": "Départs testés", "first_ruin_start": "Départs ruinés (ex.)",
    "regime": "Régime", "ruin_dates": "Dates des ruines",
    "cagr_mean_hist": "CAGR moy. historique complet", "cagr_min_hist": "CAGR min historique",
    "max_dd_worst_hist": "Pire DD historique", "ruins_total_hist": "Ruines historique",
    "cagr BTC_hist": "CAGR BTC hist.", "cagr ETH_hist": "CAGR ETH hist.", "cagr SOL_hist": "CAGR SOL hist.",
})


def _family(row) -> str:
    return "always" if row["regime"] == ALWAYS else row["mode"]


def _scatter(R) -> str:
    t = R["table"].copy()
    t["family"] = t.apply(_family, axis=1)
    fig = go.Figure()
    for fam in ("always", "long", "switch"):
        g = t[t["family"] == fam]
        for ruined, sym in ((False, "circle"), (True, "x")):
            gg = g[(g["ruins_total"] > 0) == ruined]
            if gg.empty:
                continue
            fig.add_trace(go.Scattergl(
                x=gg["max_dd_worst"].clip(lower=-1), y=gg["cagr_mean"].clip(lower=-1, upper=3), mode="markers",
                name=f"{FAMILY_NAME[fam]}{' — avec ruine' if ruined else ''}",
                marker=dict(size=7 if not ruined else 6, color=FAMILY_COLOR[fam], symbol=sym,
                            opacity=0.75 if not ruined else 0.45, line=dict(width=0)),
                text=gg["strategy"] + "<br>" + gg["label"],
                hovertemplate="%{text}<br>CAGR moyen %{y:.0%} — pire DD %{x:.0%}<extra></extra>"))
    fig.update_layout(title="Toutes les stratégies testées : CAGR moyen (3 actifs) vs pire drawdown",
                      xaxis_title="Pire drawdown (sur les 3 actifs)", yaxis_title="CAGR moyen (plafonné à 300 %)",
                      xaxis_tickformat=".0%", yaxis_tickformat=".0%", hovermode="closest")
    return fig_html(fig, 560)


def _top_tables(R, cfg) -> str:
    cols = ["strategy", "label", "cagr_mean", "cagr BTC", "cagr ETH", "cagr SOL", "max_dd_worst", "ruins_total",
            "cagr_mean_oos", "cagr_min_oos", "ruins_total_oos"]
    raw = R["raw_top"]
    rob = R["robust_top"]
    v = cfg["validation"]
    return ("<h3>Meilleure configuration de chaque famille (CAGR moyen, période complète)</h3>" +
            table(R["by_strategy"], cols) +
            "<h3>Meilleure configuration SANS ruine de chaque famille (score de robustesse)</h3>" +
            table(R["by_strategy_robust"], ["strategy", "label", "score", "cagr_mean", "cagr_min", "cagr BTC",
                                            "cagr ETH", "cagr SOL", "max_dd_worst", "cagr_mean_oos", "cagr_min_oos"]) +
            "<h3>Palmarès brut — 30 meilleurs CAGR moyens</h3>" + table(raw, cols, max_rows=30) +
            f"<h3>Palmarès robuste — classés sur l'IS (→ {v['in_sample_end'][:10]}), tenue hors échantillon</h3>" +
            table(rob, ["strategy", "label", "score_is", "cagr_mean_is", "cagr_min_is", "ruins_total_is",
                        "cagr_mean_oos", "cagr_min_oos", "max_dd_worst_oos", "ruins_total_oos", "cagr_mean",
                        "max_dd_worst", "ruins_total"], max_rows=30))


def _survivors(R) -> str:
    sv = R["survivors"]
    t = R["table"]
    n_all = len(t)
    n_hist = int((t["ruins_total_hist"] == 0).sum())
    intro = (f"<p class='muted'>{len(sv)} stratégies sur {n_all} n'ont aucune ruine ni sur la période choisie ni sur "
             f"l'historique complet (2017 → pour BTC/ETH, 2020 → pour SOL) ; {n_hist} n'ont aucune ruine sur l'historique "
             "complet. Classement par CAGR moyen sur la période choisie.</p>")
    by = sv.groupby("strategy").head(1)
    return (intro + "<h3>Meilleur survivant de chaque famille</h3>" +
            table(by, ["strategy", "label", "cagr_mean", "cagr BTC", "cagr ETH", "cagr SOL", "max_dd_worst",
                       "cagr_mean_oos", "cagr_mean_hist", "cagr_min_hist", "max_dd_worst_hist"]) +
            "<h3>30 meilleurs survivants</h3>" +
            table(sv, ["strategy", "label", "cagr_mean", "cagr_min", "max_dd_worst", "cagr_mean_oos", "cagr_min_oos",
                       "cagr_mean_hist", "cagr BTC_hist", "cagr ETH_hist", "cagr SOL_hist", "max_dd_worst_hist"],
                  max_rows=30))


def _neighbourhood(R) -> str:
    t = R["table"].copy()
    x = t["label"].str.extract(r"^\S+ \| \S+ \| x(\d) N(\d+)")
    t["L"], t["N"] = x[0].astype(int), x[1].astype(int)
    t["short"] = t["label"].str.extract(r"short (x\d N\d+)")[0].fillna("")
    t["famille"] = t["strategy"] + np.where(t["short"] != "", " (short " + t["short"] + ")", "")
    t["surv"] = (t["ruins_total"] == 0) & (t["ruins_total_hist"] == 0)
    g = t.groupby(["famille", "L", "N"]).agg(rate=("surv", "mean"), cagr=("cagr_mean", "median"),
                                             dd_hist=("max_dd_worst_hist", "median"),
                                             cagr_hist=("cagr_mean_hist", "median")).reset_index()
    p = g.pivot_table(index="famille", columns=["L", "N"], values="rate")
    c = g.pivot_table(index="famille", columns=["L", "N"], values="cagr")
    txt = [[f"{p.iloc[i, j]:.0%}<br>{c.iloc[i, j]:+.0%}" for j in range(p.shape[1])] for i in range(p.shape[0])]
    fig = go.Figure(go.Heatmap(z=p.to_numpy(), x=[f"x{a} N{b}" for a, b in p.columns], y=list(p.index), text=txt,
                               texttemplate="%{text}", textfont=dict(size=9), zmin=0, zmax=1,
                               colorscale=[[0, "#b52b2b"], [0.5, "#f0efec"], [1, "#1c5cab"]],
                               hovertemplate="%{y} — %{x}<br>survie %{z:.0%}<extra></extra>"))
    fig.update_layout(title="Part des 9 variantes (déclencheur × TP) qui survivent à la période choisie ET à tout "
                            "l'historique — en dessous : CAGR médian depuis le départ choisi", hovermode="closest",
                      margin=dict(l=380))
    zone = g[g["rate"] == 1.0].sort_values("cagr", ascending=False).head(20)
    zone = zone.assign(config="x" + zone["L"].astype(str) + " N" + zone["N"].astype(str))
    PCT_COLS.update({"rate", "cagr", "dd_hist", "cagr_hist"})
    COL_NAMES.update({"famille": "Famille", "rate": "Survie des variantes", "cagr": "CAGR médian (période)",
                      "dd_hist": "DD médian historique", "cagr_hist": "CAGR médian historique"})
    return (fig_html(fig, 120 + 30 * len(p)) +
            "<h3>Zones où 100 % des variantes survivent, classées par CAGR médian</h3>" +
            table(zone, ["famille", "config", "rate", "cagr", "cagr_hist", "dd_hist"]))


def _per_asset(R) -> str:
    g = R["grid"][R["grid"]["period"] == "full"]
    out = []
    for a in sorted(g["asset"].unique()):
        d = g[g["asset"] == a].sort_values("cagr", ascending=False).head(8)
        out.append(f"<h3>{a}</h3>" + table(d, ["strategy", "label", "cagr", "max_dd", "sharpe", "n_ruins_reinject",
                                               "funding", "bh_cagr"]))
    return "".join(out)


def _start_block(R) -> str:
    s = R["start_sens"]
    if s.empty:
        return "<p>Non calculé.</p>"
    s = s.assign(ruined_any=s["n_ruins_reinject"] > 0)
    g = s.groupby(["key", "strategy", "label", "start"]).agg(cagr_min=("cagr", "min"),
                                                             ruined=("ruined_any", "any")).reset_index()
    keys = list(dict.fromkeys(R["picks"]["key"]))
    piv = g.pivot_table(index="key", columns="start", values="cagr_min").reindex(keys)
    rv = g.pivot_table(index="key", columns="start", values="ruined", aggfunc="max").reindex(keys)
    labels = R["picks"].set_index("key")
    ylab = [f"{k} {labels.loc[k, 'strategy'][:38]} | {labels.loc[k, 'label'][:42]}" for k in piv.index]
    z = piv.to_numpy(float)
    txt = [["R" if rv.iloc[i, j] else "" for j in range(z.shape[1])] for i in range(z.shape[0])]
    sim_start = pd.Timestamp(R["config"]["simulation"]["start"], tz="UTC") if R["config"]["simulation"].get("start") else None
    fig = go.Figure(go.Heatmap(z=np.clip(z, -1, 1), x=[c.strftime("%Y-%m") for c in piv.columns], y=ylab,
                               text=txt, texttemplate="%{text}", colorscale=DIVERGING, zmid=0, zmin=-1, zmax=1,
                               hovertemplate="%{y}<br>départ %{x} : CAGR min %{z:.0%}<extra></extra>"))
    if sim_start is not None:
        fig.add_vline(x=sim_start.strftime("%Y-%m"), line_color="#0b0b0b", line_width=2)
    fig.update_layout(title="Sensibilité à la date de départ — CAGR minimum sur les 3 actifs (R = au moins une ruine). "
                            "Trait noir = départ retenu.", hovermode="closest", margin=dict(l=520))
    summ = s.groupby(["key", "strategy", "label"]).apply(lambda x: pd.Series({
        "n_starts": x["start"].nunique(),
        "share_ruined": x.groupby("start")["ruined_any"].any().mean(),
        "cagr_median": x.groupby("start")["cagr"].min().median(),
        "cagr_worst": x.groupby("start")["cagr"].min().min(),
        "cagr_best": x.groupby("start")["cagr"].min().max(),
        "first_ruin_start": ", ".join(sorted({d.strftime('%Y-%m') for d in x.loc[x['ruined_any'], 'start']})[:6])})).reset_index()
    summ["_o"] = summ["key"].map({k: i for i, k in enumerate(keys)})
    summ = summ.sort_values("_o").drop(columns="_o")
    return fig_html(fig, 120 + 34 * len(keys)) + table(summ)


def _out_block(R) -> str:
    o = R["out_period"]
    p = o.pivot_table(index=["key", "strategy", "label"], columns=["window", "asset"], values="cagr")
    r = o.pivot_table(index=["key", "strategy", "label"], columns=["window", "asset"], values="n_ruins_reinject")
    out = []
    for w in dict.fromkeys(o["window"]):
        pw = p[w].copy()
        rw = r[w]
        cols = list(pw.columns)
        for c in cols:
            pw[c] = [("RUINE ×%d" % rw.loc[i, c]) if rw.loc[i, c] > 0 else f"{v:+.1%}" for i, v in pw[c].items()]
        pw = pw.reset_index()
        pw["_o"] = pw["key"].str[1:].astype(int)
        out.append(f"<h3>{w}</h3>" + table(pw.sort_values("_o").drop(columns="_o")))
    return "".join(out)


def _curves(R) -> str:
    out = []
    for a, df in R["curves"].items():
        fig = go.Figure()
        cols = [c for c in df.columns if c != "Buy & hold"]
        for i, col in enumerate(cols):
            fig.add_trace(go.Scatter(x=df.index, y=df[col].where(df[col] > 0), name=col[:90],
                                     line=dict(width=1.8, color=SERIES[i % 8])))
        fig.add_trace(go.Scatter(x=df.index, y=df["Buy & hold"], name="Buy & hold", line=dict(width=2, color=BH_COLOR)))
        fig.update_layout(title=f"{a} — capital (échelle log)", yaxis_type="log", legend=dict(font=dict(size=9)))
        out.append(fig_html(fig, 540))
    return "".join(out)


def build_best_report(cfg: dict) -> str:
    R = load_best(cfg)
    C = R["config"]
    raw = R["raw_top"].iloc[0]
    rob = R["robust_top"].iloc[0]
    ss = R["start_sens"]
    k1 = R["picks"]["key"].iloc[0]
    s1 = ss[ss["key"] == k1]
    share = s1.assign(r=s1["n_ruins_reinject"] > 0).groupby("start")["r"].any().mean() if len(s1) else np.nan
    tiles = "<div class='tiles'>" + "".join([
        tile(f"{raw['cagr_mean']:+.0%}", f"meilleur CAGR moyen : {raw['strategy']} — {raw['label']}"),
        tile(f"{raw['max_dd_worst']:.0%}", "pire drawdown de cette configuration", True),
        tile(f"{share:.0%}", "des dates de départ 2022-2024 où cette configuration aurait été ruinée", share > 0),
        tile(f"{rob['cagr_mean_oos']:+.0%}", f"CAGR moyen hors échantillon de la meilleure robuste : {rob['label']}",
             rob["cagr_mean_oos"] < 0),
    ]) + "</div>"
    concl = resolve(C.get("best", {}).get("conclusion_path", "reports/conclusion_palmares.html"))
    concl_html = concl.read_text(encoding="utf-8") if concl.exists() else ""
    start = C["simulation"].get("start")
    warn = (f"<div class='concl warn'><p><b>Biais de sélection.</b> La date de départ ({start}) a été choisie après coup "
            "pour exclure des liquidations. Les performances ci-dessous sont donc optimistes par construction. Les "
            "sections « Sensibilité à la date de départ » et « Hors période » mesurent ce biais : une stratégie n'est "
            "crédible que si elle survit aussi aux départs voisins et à l'historique antérieur.</p></div>") if start else ""
    v = C["validation"]
    nb = R["table"].shape[0]
    method = (f"<p class='muted'>{nb} stratégies testées sur BTC, ETH et SOL ({start or 'historique complet'} → aujourd'hui) : "
              "3 déclencheurs × 3 TP × 4 leviers × 3 tailles, en long permanent, en long filtré par 5 régimes, et en bascule "
              f"long/short avec un short x2 ou x3 N20. IS → {v['in_sample_end'][:10]}, OOS {v['out_sample_start']} →. "
              "« Macro » = calendrier daté a posteriori (non utilisable en temps réel). Mêmes hypothèses de coûts, "
              "funding, liquidation et ordre intra-bougie que les autres rapports.</p>")
    body = [
        section("synthese", "Synthèse", tiles + warn + concl_html),
        section("nuage", "Vue d'ensemble", method + _scatter(R)),
        section("palmares", "Palmarès", _top_tables(R, C)),
        section("survivants", "Les survivants : performants ET sans ruine sur tout l'historique", _survivors(R)),
        section("voisinage", "Robustesse du voisinage : levier × tranches", _neighbourhood(R),
                "Une bonne configuration isolée parmi des voisines qui se font liquider est un coup de chance. "
                "Ici, chaque case agrège les 9 variantes de déclencheur et de TP d'un même levier × tranches."),
        section("actifs", "Meilleures performances par actif", _per_asset(R)),
        section("depart", "Sensibilité à la date de départ", _start_block(R),
                "Pour chaque famille : la meilleure configuration brute, la meilleure robuste et le meilleur survivant, "
                "rejoués en démarrant le 1er de chaque mois, jusqu'à aujourd'hui." + table(R["picks"], ["key", "source",
                "strategy", "label"])),
        section("hors", "Hors de la période choisie", _out_block(R),
                "Mêmes configurations sur l'historique complet, sur 2022 entier, et sur la période exclue."),
        section("courbes", "Courbes de capital", _curves(R)),
    ]
    nav = "".join(f"<a href='#{i}'>{t}</a>" for i, t in (
        ("synthese", "Synthèse"), ("nuage", "Vue d'ensemble"), ("palmares", "Palmarès"),
        ("survivants", "Survivants"), ("voisinage", "Voisinage"), ("actifs", "Par actif"),
        ("depart", "Date de départ"), ("hors", "Hors période"), ("courbes", "Courbes")))
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    doc = f"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Palmarès des dixièmes</title><style>{CSS}</style><script>{get_plotlyjs()}</script></head><body>
<header><div class="in"><h1>Palmarès des meilleures performances{" — depuis " + str(start) if start else ""}</h1>
<div class="muted">Stratégie des « dixièmes », BTC, ETH, SOL — généré le {now} (calcul : {R.get('elapsed_s', 0):.0f} s)</div>
<nav>{nav}</nav></div></header><main>{''.join(body)}</main></body></html>"""
    path = resolve(C.get("best", {}).get("report_path", "reports/rapport_palmares.html"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc, encoding="utf-8")
    return str(path)

