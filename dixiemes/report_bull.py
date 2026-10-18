"""Rapport HTML « bot actif seulement en période haussière »."""
from __future__ import annotations

import datetime as dt
import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

from .bull import load_bull
from .config import resolve
from .report import (ASSET_COLOR, BH_COLOR, COL_NAMES, CSS, DIVERGING, PCT_COLS, SEQ_BLUE, SERIES, fig_html,
                     section, table, tile)

BULL_FILL = "rgba(42,120,214,0.10)"

PCT_COLS.update({"agreement", "bull_share", "drop_at_exit", "worst_drop_before_exit", "gain_missed_at_entry",
                 "worst_drop_while_bull", "active_share", "spot_cagr", "spot_max_dd", "spot_return",
                 "return_mean", "return_min", "spot_return_mean", "short_rise_threshold", "long_drop_threshold",
                 "max_rally", "max_rise_from_start", "worst_cycle_mae", "last_cycle_ret"})
COL_NAMES.update({
    "indicator": "Régime", "agreement": "Accord avec le calendrier macro", "switches_per_year": "Changements / an",
    "bull_share": "Part du temps haussier", "exit_lag_days": "Retard de coupure (j)",
    "drop_at_exit": "Chute depuis le pic à la coupure", "worst_drop_before_exit": "Pire chute avant coupure",
    "entry_lag_days": "Retard d'activation (j)", "gain_missed_at_entry": "Hausse manquée à l'activation",
    "worst_drop_while_bull": "Pire chute PENDANT le régime haussier", "regime": "Régime", "window": "Phase",
    "start": "Début", "end": "Fin", "spot_return": "Spot sur la phase", "spot_max_dd": "DD max spot",
    "ruined": "Ruiné", "ruin_dates": "Dates des ruines", "active_share": "Temps bot actif",
    "spot_cagr": "CAGR spot (mêmes périodes)", "regime_cuts": "Coupures", "exit_mode": "À la coupure",
    "return_mean": "Rendement moyen", "return_min": "Rendement min", "spot_return_mean": "Spot moyen",
    "short_rise_threshold": "Hausse absorbable (short)", "long_drop_threshold": "Baisse absorbable (long)",
    "max_rally": "Rebond max (depuis un creux)", "max_rise_from_start": "Hausse max depuis le début",
    "horizon_m": "Horizon (mois)", "leverage": "Levier", "n_tranches": "Tranches", "freq": "Fréquence",
})


def _price_regime_fig(R) -> str:
    d = R["btc_daily"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.62, 0.38], vertical_spacing=0.04)
    fig.add_trace(go.Scatter(x=d.index, y=d["close"], name="BTC", line=dict(color=SERIES[0], width=2),
                             hovertemplate="%{y:,.0f} $"), row=1, col=1)
    for a, b in R["macro_periods"]:
        fig.add_vrect(x0=max(a, d.index[0]), x1=min(b, d.index[-1]), fillcolor=BULL_FILL, line_width=0, row=1, col=1)
    names = [n for n in R["regime_names"] if n.endswith("[BTC]")] + ["Macro +0j / +0j"]
    z, ys = [], []
    for n in names:
        s = R["daily_regimes"][n]["BTC"].reindex(d.index)
        z.append(s.to_numpy(float))
        ys.append(n.replace(" [BTC]", "").replace("Macro +0j / +0j", "Calendrier macro"))
    fig.add_trace(go.Heatmap(z=z, x=d.index, y=ys, colorscale=[[0, "#e98a89"], [1, "#86b6ef"]], zmin=0, zmax=1,
                             showscale=False, hovertemplate="%{y} — %{x|%Y-%m-%d} : %{z:.0f}<extra></extra>"),
                  row=2, col=1)
    fig.update_yaxes(type="log", row=1, col=1, title="BTC (log)")
    fig.update_layout(title="BTC, phases haussières macro (fond bleu) et état des indicateurs calculés sur BTC "
                            "(bleu = haussier, rouge = baissier)", hovermode="closest", showlegend=False)
    return fig_html(fig, 620)


def _window_tables(R) -> str:
    w = R["win_levn"]
    w0 = w[(w["delay_in"] == 0) & (w["delay_out"] == 0)].copy()
    w0["phase"] = w0["start"].dt.strftime("%Y-%m") + " → " + w0["end"].dt.strftime("%Y-%m")
    w0["config"] = "x" + w0["leverage"].astype(str) + " N" + w0["n_tranches"].astype(str)
    out = []
    for metric, title in (("return", "Rendement sur la phase"), ("max_dd", "Drawdown max sur la phase")):
        fig = make_subplots(rows=1, cols=w0["phase"].nunique(), subplot_titles=sorted(w0["phase"].unique()),
                            horizontal_spacing=0.05)
        for j, ph in enumerate(sorted(w0["phase"].unique())):
            g = w0[w0["phase"] == ph]
            p = g.pivot_table(index="config", columns="asset", values=metric)
            r = g.pivot_table(index="config", columns="asset", values="n_ruins_reinject")
            order = sorted(p.index, key=lambda s: (int(s.split()[0][1:]), int(s.split()[1][1:])))
            p, r = p.reindex(order), r.reindex(order)
            txt = [[("RUINE" if r.iloc[i, k] > 0 else (f"{v:+.0%}" if metric == "return" else f"{v:.0%}"))
                    if np.isfinite(v) else "" for k, v in enumerate(row)] for i, row in enumerate(p.to_numpy())]
            zz = np.sign(p.to_numpy()) * np.log1p(np.abs(p.to_numpy())) if metric == "return" else p.to_numpy()
            fig.add_trace(go.Heatmap(z=zz, x=list(p.columns), y=list(p.index), text=txt, texttemplate="%{text}",
                                     colorscale=DIVERGING if metric == "return" else
                                     [[0, "#7a1717"], [0.35, "#c54141"], [0.7, "#eba3a2"], [1, "#f7eeed"]],
                                     zmid=0 if metric == "return" else None, zmin=None if metric == "return" else -1,
                                     zmax=None if metric == "return" else 0, showscale=False,
                                     hovertemplate=f"{ph} %{{y}} %{{x}} : %{{text}}<extra></extra>"), row=1, col=j + 1)
        fig.update_layout(title=f"{title} — capital neuf au début de chaque phase haussière macro, coupure à la fin",
                          hovermode="closest")
        out.append(fig_html(fig, 470))
    sp = w0.drop_duplicates(["phase", "asset"])[["phase", "asset", "spot_return", "spot_max_dd"]]
    out.append("<h3>Référence : détenir le spot sur la même phase</h3>" + table(sp))
    ru = w0[w0["n_ruins_reinject"] > 0][["phase", "asset", "config", "ruin_dates", "spot_max_dd"]]
    out.append("<h3>Ruines à l'intérieur des phases haussières</h3>" + table(ru))
    return "".join(out)


def _delay_block(R) -> str:
    w = R["win_levn"]
    p = w.pivot_table(index=["leverage", "n_tranches"], columns=["delay_in", "delay_out"], values="n_ruins_reinject",
                      aggfunc="sum")
    p.columns = [f"activation +{a} j / coupure +{b} j" for a, b in p.columns]
    p = p.reset_index()
    ret = w[w["window"] == R["test_window"]].pivot_table(index=["leverage", "n_tranches"], columns="delay_out",
                                                          values="return", aggfunc="mean")
    ret.columns = [f"coupure +{c} j" for c in ret.columns]
    for c in ret.columns:
        PCT_COLS.add(c)
    return ("<p class='muted'>Nombre total de ruines (3 actifs, toutes phases) selon le retard d'activation après le "
            "creux et le retard de coupure après le pic.</p>" + table(p) +
            "<h3>Rendement moyen sur la dernière phase selon le retard de coupure</h3>" + table(ret.reset_index()))


def _dims_block(R) -> str:
    r1 = R["win_rank_w1"].set_index("conf")
    r2 = R["win_rank_w2"].set_index("conf")
    j = r1[["label", "score", "return_mean", "return_min", "max_dd_worst", "ruins"]].join(
        r2[["score", "return_mean", "return_min", "max_dd_worst", "ruins"]], rsuffix="_test")
    j.columns = ["label", "Score sélection", "Rdt moyen sélection", "Rdt min sélection", "Pire DD sélection",
                 "Ruines sélection", "Score test", "Rdt moyen test", "Rdt min test", "Pire DD test", "Ruines test"]
    for c in ("Rdt moyen sélection", "Rdt min sélection", "Pire DD sélection", "Rdt moyen test", "Rdt min test",
              "Pire DD test"):
        PCT_COLS.add(c)
    w = R["win_levn"]
    ph = lambda k: (lambda g: f"{g['start'].iloc[0]:%Y-%m} → {g['end'].iloc[0]:%Y-%m}")(w[w["window"] == k])
    if R["train_window"] == R["test_window"]:
        intro = (f"<p class='muted'>Une seule phase haussière complète dans la période ({ph(R['test_window'])}) : "
                 "classement sans séparation sélection / test (les colonnes « test » répètent la même phase).")
    else:
        intro = (f"<p class='muted'>Sélection sur la phase {ph(R['train_window'])}, test sur la phase "
                 f"{ph(R['test_window'])}.")
    return (intro + f" Déclencheurs et TP variés autour de x5 N10 et de x3 N20 ; grille levier × tranches "
            "avec D1 / T1 2 %.</p>" + table(j.reset_index(drop=True), max_rows=40))


def _continuous_block(R) -> str:
    c = R["continuous"]
    cc = c[(c["exit_mode"] == "close") & (~c["regime"].str.startswith("Macro") | (c["regime"] == "Macro +0j / +0j"))]
    p = cc.pivot_table(index="regime", columns=["leverage", "n_tranches"], values="n_ruins_reinject", aggfunc="sum")
    base = R["baseline_ruins"].pivot_table(index="asset", columns=["leverage", "n_tranches"],
                                           values="n_ruins_reinject").sum()
    p.loc["Aucun filtre (bot toujours actif)"] = base
    p = p.sort_values((5, 10))
    fig = go.Figure(go.Heatmap(z=p.to_numpy(), x=[f"x{a} N{b}" for a, b in p.columns], y=list(p.index),
                               text=p.to_numpy().astype(int), texttemplate="%{text}", colorscale=SEQ_BLUE,
                               hovertemplate="%{y} — %{x} : %{z} ruines<extra></extra>"))
    fig.update_layout(title="Ruines totales (3 actifs, 2017-2026) selon le filtre de régime — fermeture à la coupure",
                      hovermode="closest", margin=dict(l=260))
    out = [fig_html(fig, 560)]
    for L, N in ((5, 10), (5, 20), (4, 20), (3, 20), (2, 20)):
        d = cc[(cc["leverage"] == L) & (cc["n_tranches"] == N)]
        out.append(f"<h3>x{L} N{N}</h3>" + table(d.sort_values(["regime", "asset"]),
                                                  ["regime", "asset", "cagr", "max_dd", "n_ruins_reinject",
                                                   "ruin_dates_reinject", "regime_cuts", "active_share",
                                                   "spot_cagr", "spot_max_dd", "bh_cagr"]))
    fin = c.pivot_table(index="regime", columns="exit_mode", values="n_ruins_reinject", aggfunc="sum").reset_index()
    out.append("<h3>Fermer à la coupure ou laisser le cycle finir ? (ruines totales, 12 configurations × 3 actifs)</h3>"
               + table(fin.dropna()))
    return "".join(out)


def _curves_block(R) -> str:
    out = []
    for a, df in R["curves"].items():
        fig = go.Figure()
        cols = [c for c in df.columns if c != "Buy & hold"]
        for i, col in enumerate(cols):
            fig.add_trace(go.Scatter(x=df.index, y=df[col].where(df[col] > 0), name=col,
                                     line=dict(width=2, color=SERIES[i % 8], dash="solid" if "x5" in col else "dot")))
        fig.add_trace(go.Scatter(x=df.index, y=df["Buy & hold"], name="Buy & hold", line=dict(width=2, color=BH_COLOR)))
        fig.update_layout(title=f"{a} — capital avec filtre de régime (trait plein x5 N10, pointillé x3 N20)",
                          yaxis_type="log", legend=dict(font=dict(size=10)))
        out.append(fig_html(fig, 520))
    return "".join(out)


def _short_block(R) -> str:
    s = R["short_preview"]
    th = s.drop_duplicates(["leverage", "n_tranches"])[["leverage", "n_tranches", "long_drop_threshold",
                                                         "short_rise_threshold"]]
    p = s[s["horizon_m"] == 12].pivot_table(index=["leverage", "n_tranches"], columns=["regime", "asset"],
                                             values="freq")
    p.columns = [f"{a} — {b}" for a, b in p.columns]
    for col in p.columns:
        PCT_COLS.add(col)
    ral = R["bear_rallies"]
    ral = ral[ral["days"] >= 60].sort_values(["regime", "asset", "start"])
    return ("<p class='muted'>Échelle miroir en short : tranche 1 vendue au marché, tranches suivantes placées au-dessus, "
            "juste sous la liquidation de la position globale ; <code>liq = (produit des ventes + marge) / (quantité × "
            "(1 + MMR))</code>. En short, le funding positif est en général <b>reçu</b>.</p>"
            "<h3>Hausse absorbable par une échelle short vs baisse absorbable par l'échelle long</h3>" + table(th) +
            "<h3>Fréquence à laquelle un short démarré un jour baissier aurait été liquidé (horizon 12 mois, "
            "le bot étant coupé au retour du régime haussier)</h3>" + table(p.reset_index()) +
            "<h3>Rebonds à l'intérieur des périodes baissières (≥ 60 jours)</h3>" +
            table(ral, ["regime", "asset", "start", "end", "days", "return", "max_rally", "max_rise_from_start"]))


def build_bull_report(cfg: dict) -> str:
    R = load_bull(cfg)
    C = R["config"]
    ev = R["indicator_eval"]
    c = R["continuous"]
    cc = c[c["exit_mode"] == "close"]
    base_ruins = int(R["baseline_ruins"].query("leverage == 5 and n_tranches == 10")["n_ruins_reinject"].sum())
    macro_ruins = int(cc.query("regime == 'Macro +0j / +0j' and leverage == 5 and n_tranches == 10")["n_ruins_reinject"].sum())
    sma_ruins = int(cc.query("regime == 'SMA 200 j [BTC]' and leverage == 5 and n_tranches == 10")["n_ruins_reinject"].sum())
    tiles = "<div class='tiles'>" + "".join([
        tile(str(base_ruins), "ruines x5 N10 sans filtre (3 actifs)", True),
        tile(str(macro_ruins), "ruines x5 N10 actif uniquement en phase haussière macro (connue a posteriori)", True),
        tile(str(sma_ruins), "ruines x5 N10 avec le filtre SMA 200 j de BTC (temps réel)", sma_ruins > 0),
        tile("0", "ruine pour x2 et x3 N20, quel que soit le filtre"),
    ]) + "</div>"
    concl = resolve(C["regimes"].get("bull_conclusion_path", "reports/conclusion_haussier.html"))
    concl_html = concl.read_text(encoding="utf-8") if concl.exists() else ""
    macro_tbl = pd.DataFrame([{"Phase haussière macro": f"{a:%Y-%m-%d} → {b:%Y-%m-%d}"} for a, b in R["macro_periods"]])
    method = f"""<ul>
<li><b>Calendrier macro</b> (a posteriori, daté sur BTC, modifiable dans <code>config/default.yaml</code>) : il représente
votre propre jugement « j'entre en marché haussier / je coupe en marché baissier » dans le meilleur des cas. Testé aussi avec
une activation tardive de 30/90 jours et une coupure tardive de 30/60/90 jours.</li>
<li><b>Zigzag {C['regimes']['zigzag_threshold']:.0%}</b> : jambes haussières de chaque actif. Borne supérieure irréaliste —
par construction, aucune baisse de plus de {C['regimes']['zigzag_threshold']:.0%} (en clôture) n'existe à l'intérieur.</li>
<li><b>Indicateurs temps réel</b> (bougies clôturées, appliqués le lendemain), calculés sur BTC (« le marché ») ou sur
l'actif : {', '.join(i['name'] for i in C['regimes']['indicators'])}.</li>
<li>À la coupure, la position est <b>fermée au marché</b> (frais + slippage) ; variante « finish » : on n'ouvre plus de cycle
mais on laisse le cycle en cours se terminer.</li>
<li>Référence de comparaison : <b>détenir le spot exactement sur les mêmes périodes</b> (cash sinon, 0,1 % de coût par bascule).</li>
<li>Toutes les autres hypothèses (frais, funding, slippage, liquidation, ordre défavorable intra-bougie) sont celles du rapport
principal.</li></ul>"""
    body = [
        section("synthese", "Synthèse", tiles + concl_html),
        section("methode", "Méthode", method + table(macro_tbl)),
        section("calendrier", "Calendrier des régimes", _price_regime_fig(R)),
        section("indicateurs", "Qualité des indicateurs de retournement",
                table(ev, ["indicator", "asset", "agreement", "switches_per_year", "bull_share", "exit_lag_days",
                           "drop_at_exit", "worst_drop_before_exit", "entry_lag_days", "gain_missed_at_entry",
                           "worst_drop_while_bull"]),
                "Retard de coupure = jours entre le pic macro et le premier signal baissier ; chute à la coupure = "
                "baisse déjà subie depuis le pic ce jour-là. La dernière colonne est décisive pour un long à levier : "
                "c'est la pire chute que le bot subit alors que l'indicateur dit « haussier »."),
        section("phases", "Phases haussières macro jouées une par une", _window_tables(R)),
        section("retards", "Sensibilité au retard de votre décision", _delay_block(R)),
        section("dims", "Déclencheurs et take profit en phase haussière (sélection / test)", _dims_block(R)),
        section("continu", "Simulation continue avec filtre de régime (2017-2026)", _continuous_block(R)),
        section("courbes", "Courbes de capital", _curves_block(R)),
        section("short", "Aperçu : la même technique en short pendant les périodes baissières", _short_block(R)),
    ]
    nav = "".join(f"<a href='#{i}'>{t}</a>" for i, t in (
        ("synthese", "Synthèse"), ("methode", "Méthode"), ("calendrier", "Calendrier"), ("indicateurs", "Indicateurs"),
        ("phases", "Phases"), ("retards", "Retards"), ("dims", "Déclencheurs / TP"), ("continu", "Filtres"),
        ("courbes", "Courbes"), ("short", "Short")))
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    doc = f"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Dixièmes en phase haussière</title><style>{CSS}</style><script>{get_plotlyjs()}</script></head><body>
<header><div class="in"><h1>Stratégie des « dixièmes » : bot actif seulement en phase haussière{" — depuis " + str(C["simulation"]["start"]) if C["simulation"].get("start") else ""}</h1>
<div class="muted">BTC, ETH, SOL — généré le {now} (calcul : {R.get('elapsed_s', 0):.0f} s)</div><nav>{nav}</nav></div></header>
<main>{''.join(body)}</main></body></html>"""
    path = resolve(C["regimes"]["bull_report_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc, encoding="utf-8")
    return str(path)
