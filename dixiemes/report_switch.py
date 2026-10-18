"""Rapport HTML de la bascule long / short."""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

from .backtest import label, make_conf
from .config import resolve
from .report import BH_COLOR, COL_NAMES, CSS, DIVERGING, PCT_COLS, SEQ_BLUE, SERIES, fig_html, section, table, tile
from .switch import load_switch, rank

MODE_FR = {"long": "Long seul (coupé en baissier)", "short": "Short seul (coupé en haussier)",
           "switch": "Bascule long ↔ short"}
PCT_COLS.update({"long_drop", "short_rise", "spot_bull_cagr", "spot_bull_max_dd", "ls1x_cagr", "ls1x_max_dd",
                 "bull_share", "adverse_move"})
COL_NAMES.update({
    "mode": "Mode", "long_drop": "Baisse absorbable (long)", "short_rise": "Hausse absorbable (short)",
    "spot_bull_cagr": "CAGR spot en haussier", "spot_bull_max_dd": "DD spot en haussier",
    "ls1x_cagr": "CAGR 1x long/short", "ls1x_max_dd": "DD 1x long/short", "bull_share": "Part haussière",
    "switches": "Bascules", "pnl_long": "PnL cycles long ($)", "pnl_short": "PnL cycles short ($)",
    "cycles_long": "Cycles long", "cycles_short": "Cycles short", "ruins_long": "Ruines long",
    "ruins_short": "Ruines short", "side": "Sens", "adverse_move": "Mouvement adverse",
    "long_lev": "Levier long", "long_n": "N long", "short_lev": "Levier short", "short_n": "N short",
    "regime": "Régime", "label": "Configuration",
})
PCT_COLS.update({f"cagr {x}" for x in ("BTC", "ETH", "SOL")})


def _cfg_name(L, N):
    return f"x{L} N{N}"


def _timeline(R) -> str:
    d = R["btc_daily"]
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.65, 0.35], vertical_spacing=0.04)
    fig.add_trace(go.Scatter(x=d.index, y=d["close"], name="BTC", line=dict(color=SERIES[0], width=2),
                             hovertemplate="%{y:,.0f} $"), row=1, col=1)
    names = list(R["regime_daily_btc"])
    z = [R["regime_daily_btc"][n].reindex(d.index).to_numpy(float) for n in names]
    fig.add_trace(go.Heatmap(z=z, x=d.index, y=[n.replace(" [BTC]", "") for n in names],
                             colorscale=[[0, "#e98a89"], [1, "#86b6ef"]], zmin=0, zmax=1, showscale=False,
                             hovertemplate="%{y} — %{x|%Y-%m-%d} : %{z:.0f}<extra></extra>"), row=2, col=1)
    fig.update_yaxes(type="log", row=1, col=1, title="BTC (log)")
    fig.update_layout(title="BTC et régimes utilisés pour la bascule (bleu = long, rouge = short)",
                      hovermode="closest", showlegend=False)
    return fig_html(fig, 520)


def _mode_tables(R) -> str:
    sym = R["sym"][R["sym"]["period"] == "full"]
    bench = R["bench"][R["bench"]["period"] == "full"]
    out = []
    for L, N in ((3, 20), (2, 20), (5, 10)):
        d = sym[(sym["long_lev"] == L) & (sym["long_n"] == N)]
        p = d.pivot_table(index="regime", columns=["mode", "asset"], values="cagr")
        ru = d.pivot_table(index="regime", columns=["mode", "asset"], values="n_ruins_reinject")
        modes = [m for m in ("long", "short", "switch") if m in p.columns.get_level_values(0)]
        fig = make_subplots(rows=1, cols=len(modes), subplot_titles=[MODE_FR[m] for m in modes],
                            horizontal_spacing=0.03, shared_yaxes=True)
        for j, m in enumerate(modes):
            z = p[m].to_numpy()
            r = ru[m].to_numpy()
            txt = [["RUINE" if r[i, k] > 0 else f"{v:+.0%}" for k, v in enumerate(row)] for i, row in enumerate(z)]
            fig.add_trace(go.Heatmap(z=np.clip(z, -1, 1), x=list(p[m].columns), y=list(p.index), text=txt,
                                     texttemplate="%{text}", colorscale=DIVERGING, zmid=0, zmin=-1, zmax=1,
                                     showscale=False, hovertemplate=f"{MODE_FR[m]} %{{y}} %{{x}} : %{{text}}<extra></extra>"),
                          row=1, col=j + 1)
        fig.update_layout(title=f"CAGR 2022 → aujourd'hui — x{L} N{N} en long ET en short", hovermode="closest",
                          margin=dict(l=230))
        out.append(fig_html(fig, 560))
    b = bench.pivot_table(index="regime", columns="asset", values=["spot_bull_cagr", "ls1x_cagr", "bh_cagr"])
    b.columns = [f"{COL_NAMES.get(a, a)} — {c}" for a, c in b.columns]
    for c in b.columns:
        PCT_COLS.add(c)
    out.append("<h3>Références sur la même période</h3>" + table(b.reset_index()))
    nf = R["nofilter"][R["nofilter"]["period"] == "full"]
    nf = nf.assign(config=nf["long_lev"].astype(str).radd("x") + " N" + nf["long_n"].astype(str))
    out.append("<h3>Échelle long sans aucun filtre (rappel)</h3>" +
               table(nf.pivot_table(index="config", columns="asset", values=["cagr", "n_ruins_reinject"])
                     .round(4).reset_index().set_axis(
                         ["config"] + [f"{a} {c}" for a, c in
                                       nf.pivot_table(index="config", columns="asset",
                                                      values=["cagr", "n_ruins_reinject"]).columns], axis=1)))
    return "".join(out)


def _ruin_heat(R) -> str:
    sym = R["sym"][R["sym"]["period"] == "full"]
    out = []
    for m in ("long", "short", "switch"):
        d = sym[sym["mode"] == m]
        p = d.pivot_table(index="regime", columns=["long_lev", "long_n"], values="n_ruins_reinject", aggfunc="sum")
        fig = go.Figure(go.Heatmap(z=p.to_numpy(), x=[_cfg_name(a, b) for a, b in p.columns], y=list(p.index),
                                   text=p.to_numpy().astype(int), texttemplate="%{text}", colorscale=SEQ_BLUE,
                                   hovertemplate="%{y} — %{x} : %{z} ruines<extra></extra>"))
        fig.update_layout(title=f"Ruines totales (3 actifs, 2022 →) — {MODE_FR[m]}", hovermode="closest",
                          margin=dict(l=230))
        out.append(fig_html(fig, 480))
    return "".join(out)


def _asym_block(R) -> str:
    C = R["config"]
    a = R["asym"]
    out = []
    for reg in R["main_regimes"]:
        d = a[(a["regime"] == reg)]
        for per, metric, title in (("full", "cagr", "CAGR minimum sur les 3 actifs"),
                                   ("full", "n_ruins_reinject", "ruines totales")):
            g = d[d["period"] == per]
            agg = "min" if metric == "cagr" else "sum"
            p = g.pivot_table(index=["long_lev", "long_n"], columns=["short_lev", "short_n"], values=metric, aggfunc=agg)
            z = p.to_numpy()
            txt = [[(f"{v:+.0%}" if metric == "cagr" else f"{int(v)}") for v in row] for row in z]
            fig = go.Figure(go.Heatmap(z=np.clip(z, -1, 1) if metric == "cagr" else z,
                                       x=[_cfg_name(*c) for c in p.columns], y=[_cfg_name(*i) for i in p.index],
                                       text=txt, texttemplate="%{text}", textfont=dict(size=9),
                                       colorscale=DIVERGING if metric == "cagr" else SEQ_BLUE,
                                       zmid=0 if metric == "cagr" else None,
                                       hovertemplate="long %{y} / short %{x} : %{text}<extra></extra>"))
            fig.update_layout(title=f"{reg} — {title} (2022 →) : lignes = échelle long, colonnes = échelle short",
                              hovermode="closest", xaxis_title="Short", yaxis_title="Long")
            out.append(fig_html(fig, 520))
    ri = R["rank_asym_is"].set_index(["regime", "conf"])
    ro = R["rank_asym_oos"].set_index(["regime", "conf"])
    rf = R["rank_asym_full"].set_index(["regime", "conf"])
    j = ri[["label", "score", "cagr_mean", "cagr_min", "max_dd_worst", "ruins_total"]].join(
        ro[["score", "cagr_mean", "cagr_min", "max_dd_worst", "ruins_total"]], rsuffix="_oos").join(
        rf[["cagr_mean", "max_dd_worst", "ruins_total"]], rsuffix="_full").reset_index().drop(columns="conf")
    j.columns = ["Régime", "label", "Score IS", "CAGR moy. IS", "CAGR min IS", "Pire DD IS", "Ruines IS",
                 "Score OOS", "CAGR moy. OOS", "CAGR min OOS", "Pire DD OOS", "Ruines OOS",
                 "CAGR moy. complet", "Pire DD complet", "Ruines complet"]
    for c in j.columns:
        if c.startswith(("CAGR", "Pire")):
            PCT_COLS.add(c)
    v = C["validation"]
    out.append(f"<h3>Classement sur l'IS (→ {v['in_sample_end'][:10]}) et tenue hors échantillon "
               f"({v['out_sample_start']} →)</h3>" + table(j, max_rows=25))
    return "".join(out)


def _short_dims_block(R) -> str:
    d = R["short_dims"]
    rows = []
    for per in ("is", "oos", "full"):
        r = rank(d, per, R["config"]).set_index("conf")
        rows.append(r[["label", "score", "cagr_mean", "cagr_min", "max_dd_worst", "ruins_total"]]
                    .add_suffix(f" {per}").rename(columns={f"label {per}": "label"}))
    j = rows[0].join(rows[1].drop(columns="label")).join(rows[2].drop(columns="label")).reset_index(drop=True)
    for c in j.columns:
        if c.startswith(("cagr", "max_dd")):
            PCT_COLS.add(c)
    return (f"<p class='muted'>Régime {R['main_regimes'][0]}, mode short seul. Variantes du déclencheur et du TP du "
            "short (miroirs des variantes long), échelle short x3 N20 et x5 N10.</p>" + table(j, max_rows=70))


def _finish_block(R) -> str:
    f = R["finish"]
    s = R["sym"][(R["sym"]["period"] == "full") & (R["sym"]["mode"] == "switch") & R["sym"]["regime"].isin(R["main_regimes"])]
    a = s.groupby("regime")["n_ruins_reinject"].sum().rename("Ruines — fermeture à la bascule")
    b = f.groupby("regime")["n_ruins_reinject"].sum().rename("Ruines — cycle mené à son terme")
    ca = s.groupby("regime")["cagr"].median().rename("CAGR médian — fermeture")
    cb = f.groupby("regime")["cagr"].median().rename("CAGR médian — terme")
    PCT_COLS.update({"CAGR médian — fermeture", "CAGR médian — terme"})
    return table(pd.concat([a, b, ca, cb], axis=1).reset_index())


def _pnl_block(R) -> str:
    s = R["sym"][(R["sym"]["mode"] == "switch") & R["sym"]["regime"].isin(R["main_regimes"])]
    s = s[((s["long_lev"] == 3) & (s["long_n"] == 20)) | ((s["long_lev"] == 5) & (s["long_n"] == 10))]
    return table(s.sort_values(["regime", "label", "asset", "period"]),
                 ["regime", "label", "asset", "period", "cagr", "max_dd", "pnl_long", "pnl_short", "cycles_long",
                  "cycles_short", "regime_cuts", "ruins_long", "ruins_short", "ruin_dates_reinject", "funding"])


def _curves(R) -> str:
    out = []
    for a, df in R["curves"].items():
        fig = go.Figure()
        cols = [c for c in df.columns if c != "Buy & hold"]
        for i, col in enumerate(cols):
            fig.add_trace(go.Scatter(x=df.index, y=df[col].where(df[col] > 0), name=col,
                                     line=dict(width=2.5 if i == 0 else 1.8, color=SERIES[i % 8])))
        fig.add_trace(go.Scatter(x=df.index, y=df["Buy & hold"], name="Buy & hold", line=dict(width=2, color=BH_COLOR)))
        fig.update_layout(title=f"{a} — capital depuis 2022 ({R['best_regime']})", yaxis_type="log",
                          legend=dict(font=dict(size=10)))
        out.append(fig_html(fig, 500))
    return "".join(out)


def build_switch_report(cfg: dict) -> str:
    R = load_switch(cfg)
    C = R["config"]
    sym = R["sym"]
    full = sym[sym["period"] == "full"]
    best = R["best_conf"]
    bb = R["asym"][(R["asym"]["conf"] == json.dumps(best, sort_keys=True)) & (R["asym"]["regime"] == R["best_regime"])]
    bf = bb[bb["period"] == "full"]
    bo = bb[bb["period"] == "oos"]
    x3 = full[(full["long_lev"] == 3) & (full["long_n"] == 20) & (full["regime"] == R["main_regimes"][0])]
    tiles = "<div class='tiles'>" + "".join([
        tile(label(best).replace(" || ", "<br>"), f"meilleure bascule (classement IS) — {R['best_regime']}"),
        tile(f"{bf['cagr'].min():+.0%} / {bf['cagr'].median():+.0%}", "CAGR min / médian 2022 → (3 actifs)",
             bf["cagr"].min() < 0),
        tile(f"{bo['cagr'].min():+.0%}", "CAGR min hors échantillon (2024-07 →)", bo["cagr"].min() < 0),
        tile(f"{bf['max_dd'].min():.0%}", "pire drawdown 2022 →", True),
        tile(str(int(bf["n_ruins_reinject"].sum())), "ruines de cette bascule", bf["n_ruins_reinject"].sum() > 0),
        tile(str(int(x3[x3["mode"] == "switch"]["n_ruins_reinject"].sum())),
             f"ruines bascule x3 N20 symétrique ({R['main_regimes'][0]})"),
    ]) + "</div>"
    concl = resolve(C.get("switch", {}).get("conclusion_path", "reports/conclusion_bascule.html"))
    concl_html = concl.read_text(encoding="utf-8") if concl.exists() else ""
    v = C["validation"]
    method = f"""<ul>
<li>Période simulée : <b>{C['simulation'].get('start') or 'tout l historique'} → aujourd'hui</b> (indicateurs amorcés sur l'historique antérieur).
IS = jusqu'au {v['in_sample_end'][:10]}, OOS = depuis le {v['out_sample_start']}.</li>
<li><b>Short miroir</b> : tranche 1 vendue au marché sur le déclencheur miroir (D1 : +2 % au-dessus de la clôture 1h
précédente ; D2 : plus bas 24 h + k·ATR ; D3 : clôture au-dessus de la Bollinger haute ; D4 : RSI repasse sous 70 ;
D5 : EMA20 + k·ATR ; D6 : réentrée k·ATR au-dessus du prix de sortie ; D7 : filtre clôture &lt; SMA 200 j).
Tranches suivantes en ventes limites placées <b>au-dessus</b>, juste sous la liquidation de la position globale :
<code>liq = (produit des ventes + marge) / (quantité × (1 + MMR))</code>, tranche k+1 à liq_k × (1 − 0,5 %).
TP = rachat limite au prix donnant le résultat net visé (frais et funding inclus).</li>
<li>Ordre intra-bougie le plus défavorable au short : ouverture → <b>haut</b> → bas → clôture ; pas de TP dans une bougie où une
tranche short a été remplie. Funding : payé par le short si le taux est négatif, <b>reçu</b> s'il est positif.</li>
<li><b>Bascule</b> : au changement de régime, le cycle ouvert est fermé au marché (frais + slippage) ; le cycle du sens opposé
peut s'ouvrir dès la bougie suivante, sur son propre déclencheur. Variante « cycle mené à son terme » testée à part.</li>
<li>Références : buy &amp; hold spot ; spot détenu en régime haussier (cash sinon) ; position perp 1x long en haussier / 1x short en
baissier (funding inclus, 0,1 % par bascule) ; échelle long sans filtre.</li>
</ul>"""
    body = [
        section("synthese", "Synthèse", tiles + concl_html),
        section("methode", "Méthode", method + "<h3>Mouvement adverse absorbable</h3>" + table(R["thresholds"])),
        section("calendrier", "Régimes", _timeline(R)),
        section("modes", "Long seul, short seul ou bascule ?", _mode_tables(R),
                "Même échelle (levier × tranches) en long et en short. Chaque case : CAGR sur 2022 → aujourd'hui, "
                "« RUINE » si au moins une liquidation totale."),
        section("ruines_grille", "Ruines selon le levier et le nombre de tranches", _ruin_heat(R)),
        section("asym", "Échelles différentes en long et en short", _asym_block(R)),
        section("shortdims", "Déclencheurs et take profit du short", _short_dims_block(R)),
        section("finish", "Fermer à la bascule ou laisser finir ?", _finish_block(R)),
        section("pnl", "D'où viennent les gains ?", _pnl_block(R)),
        section("courbes", "Courbes de capital", _curves(R)),
        section("ruines", "Événements de ruine en bascule", table(R["ruins"], max_rows=300)),
    ]
    nav = "".join(f"<a href='#{i}'>{t}</a>" for i, t in (
        ("synthese", "Synthèse"), ("methode", "Méthode"), ("calendrier", "Régimes"), ("modes", "Modes"),
        ("ruines_grille", "Ruines"), ("asym", "Long ≠ short"), ("shortdims", "Short : signaux"),
        ("finish", "Fermer ou finir"), ("pnl", "Gains"), ("courbes", "Courbes"), ("ruines", "Liste des ruines")))
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    doc = f"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bascule long short</title><style>{CSS}</style><script>{get_plotlyjs()}</script></head><body>
<header><div class="in"><h1>Stratégie des « dixièmes » : bascule long ↔ short selon le régime</h1>
<div class="muted">BTC, ETH, SOL — {C['simulation'].get('start') or 'historique complet'} → aujourd'hui — généré le {now} (calcul : {R.get('elapsed_s', 0):.0f} s)</div>
<nav>{nav}</nav></div></header><main>{''.join(body)}</main></body></html>"""
    path = resolve(C.get("switch", {}).get("report_path", "reports/rapport_bascule.html"))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc, encoding="utf-8")
    return str(path)
