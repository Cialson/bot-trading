"""Rapport HTML autonome (plotly intégré) à partir de results/results.pkl."""
from __future__ import annotations

import datetime as dt
import html
import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots
from scipy import stats

from .backtest import label
from .config import resolve
from .pipeline import load_results

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
BH_COLOR = "#8a8984"
ASSET_COLOR = {"BTC": SERIES[0], "ETH": SERIES[1], "SOL": SERIES[2]}
SEQ_BLUE = [[0, "#f0efec"], [0.25, "#b7d3f6"], [0.5, "#6da7ec"], [0.75, "#2a78d6"], [1, "#104281"]]
SEQ_RED = [[0, "#7a1717"], [0.35, "#c54141"], [0.7, "#eba3a2"], [1, "#f7eeed"]]   # -100 % (foncé) -> 0 % (clair)
DIVERGING = [[0, "#b52b2b"], [0.25, "#e98a89"], [0.5, "#f0efec"], [0.75, "#86b6ef"], [1, "#1c5cab"]]
EXIT_NAMES = {1: "TP", 2: "TP suiveur", 3: "Ruine", 4: "Fin des données"}

PCT_COLS = {"total_return", "cagr", "bh_return", "bh_cagr", "bh_max_dd", "max_dd", "worst_cycle", "win_rate",
            "time_in_position", "cagr_mean", "cagr_min", "max_dd_worst", "cagr_is", "cagr_oos", "max_dd_is",
            "max_dd_oos", "test_return", "test_max_dd", "vol_daily_ann", "vol_hourly_ann", "return", "worst_day",
            "threshold", "threshold_theory", "freq", "avg_ret", "median_ret", "growth_per_year", "strategy_return",
            "p_ruin_1y", "p_ruin_3y", "median_ret_1y", "median_ret_3y", "p5_ret_3y", "p_loss_3y", "median_max_dd",
            "median_bh_3y", "max_drop_peak_trough", "max_drop_from_start", "sigma_now", "sigma_episode",
            "sigma_pre", "drop_from_entry", "drop_3m", "drop_6m", "drop_12m", "vol", "cagr_full", "max_dd_full",
            "first", "last", "slope_per_year"}

LAYOUT = dict(template="plotly_white", font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#0b0b0b"),
              margin=dict(l=60, r=20, t=50, b=50), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#fcfcfb",
              hovermode="x unified", legend=dict(orientation="h", y=-0.18))

COL_NAMES = {
    "label": "Configuration", "asset": "Actif", "period": "Période", "score": "Score", "cagr_mean": "CAGR moyen",
    "cagr_min": "CAGR min", "max_dd_worst": "Pire DD", "sharpe_mean": "Sharpe moyen", "calmar_median": "Calmar médian",
    "ruins_total": "Ruines (total)", "cycles_per_month": "Cycles/mois", "total_return": "Rendement total",
    "cagr": "CAGR", "bh_cagr": "CAGR B&H", "bh_return": "Rendement B&H", "max_dd": "DD max", "bh_max_dd": "DD max B&H",
    "sharpe": "Sharpe", "sortino": "Sortino", "calmar": "Calmar", "n_cycles": "Cycles", "avg_cycle_days": "Durée moy. (j)",
    "max_cycle_days": "Durée max (j)", "time_in_position": "Temps en position", "worst_cycle": "Pire cycle",
    "win_rate": "Cycles gagnants", "avg_tranches": "Tranches moy.", "max_tranches": "Tranches max",
    "n_ruins": "Ruine (arrêt)", "n_ruins_reinject": "Ruines (réinj.)", "ruin_dates_reinject": "Dates des ruines",
    "fees": "Frais ($)", "funding": "Funding ($)", "final_equity": "Capital final ($)",
    "year": "Année", "days": "Jours", "vol_daily_ann": "Vol. ann. (journalière)", "vol_hourly_ann": "Vol. ann. (horaire)",
    "return": "Rendement", "worst_day": "Pire jour", "metric": "Mesure", "n_years": "Années", "slope_per_year": "Pente / an",
    "p_value_ols": "p (MCO)", "kendall_tau": "τ de Kendall", "p_value_kendall": "p (Kendall)", "first": "Première année",
    "last": "Dernière année", "threshold": "Seuil (MMR + marge)", "threshold_theory": "Seuil théorique", "config": "Config",
    "drop_3m": "Pire chute 3 mois", "drop_6m": "Pire chute 6 mois", "drop_12m": "Pire chute 12 mois",
    "regime": "Quartile", "vol_range": "Vol. 30 j", "avg_ret": "Rendement moy. / cycle", "avg_days": "Durée moy. (j)",
    "ruins": "Ruines", "growth_per_year": "Croissance / an", "strategy_return": "Rendement stratégie",
    "p_ruin_1y": "P(ruine) 1 an", "p_ruin_3y": "P(ruine) 3 ans", "median_ret_1y": "Rendement médian 1 an",
    "median_ret_3y": "Rendement médian 3 ans", "p5_ret_3y": "5e centile 3 ans", "p_loss_3y": "P(perte) 3 ans",
    "median_max_dd": "DD max médian", "median_bh_3y": "B&H médian 3 ans", "n_paths": "Chemins",
    "episode": "Épisode", "mode": "Mise à l'échelle", "scale": "Facteur", "sigma_episode": "σ épisode",
    "sigma_pre": "σ 12 mois avant", "sigma_now": "σ 12 derniers mois", "max_drop_peak_trough": "Chute pic-creux",
    "max_drop_from_start": "Chute depuis le début", "cycle_start": "Début du cycle", "ruin_date": "Date de ruine",
    "entry_price": "Prix tranche 1", "liquidation_price": "Prix de liquidation", "drop_from_entry": "Chute depuis l'entrée",
    "tranches": "Tranches", "duration_days": "Durée (j)", "capital_lost": "Capital perdu ($)", "funding_paid": "Funding payé ($)",
    "window_start": "Début apprentissage", "train_end": "Fin apprentissage / début test", "test_end": "Fin test",
    "train_score": "Score apprentissage", "strategy": "Stratégie", "test_windows": "Fenêtres",
    "median_test_return": "Rendement médian / fenêtre", "worst_test_return": "Pire fenêtre", "final": "Capital final ($)",
    "cagr_is": "CAGR IS", "cagr_oos": "CAGR OOS", "sharpe_is": "Sharpe IS", "sharpe_oos": "Sharpe OOS",
    "n_ruins_reinject_is": "Ruines IS", "n_ruins_reinject_oos": "Ruines OOS", "flags": "Signalements",
    "actifs": "Actifs", "effondrements": "Effondrements",
}


# --------------------------------------------------------------------------- #
def fmt_val(col, v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "–"
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "∞" if v > 0 else "−∞"
        if col in PCT_COLS:
            return f"{v:+.1%}" if col in {"total_return", "cagr", "bh_return", "bh_cagr", "cagr_mean", "cagr_min",
                                            "cagr_is", "cagr_oos", "test_return", "return", "avg_ret",
                                            "median_ret", "growth_per_year", "strategy_return", "median_ret_1y",
                                            "median_ret_3y", "p5_ret_3y", "median_bh_3y", "cagr_full",
                                            "slope_per_year"} else f"{v:.1%}"
        if abs(v) >= 1000:
            return f"{v:,.0f}".replace(",", " ")
        return f"{v:.2f}"
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d")
    return html.escape(str(v))


def table(df: pd.DataFrame, cols=None, max_rows=None, highlight=None) -> str:
    if df is None or len(df) == 0:
        return "<p class='muted'>Aucune donnée.</p>"
    cols = cols or list(df.columns)
    d = df[cols] if max_rows is None else df[cols].head(max_rows)
    head = "".join(f"<th>{html.escape(COL_NAMES.get(c, c))}</th>" for c in cols)
    body = []
    for _, r in d.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cls = ""
            if isinstance(v, (float, np.floating)) and np.isfinite(v) and c in PCT_COLS | {"score", "sharpe", "calmar"}:
                cls = " class='neg'" if v < 0 else ""
            cells.append(f"<td{cls}>{fmt_val(c, v)}</td>")
        rc = " class='hl'" if highlight is not None and highlight(r) else ""
        body.append(f"<tr{rc}>{''.join(cells)}</tr>")
    return f"<div class='tbl'><table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def fig_html(fig: go.Figure, height=420) -> str:
    fig.update_layout(**LAYOUT, height=height)
    fig.update_xaxes(showline=True, linecolor="#d6d5d0", gridcolor="#ecebe7")
    fig.update_yaxes(showline=True, linecolor="#d6d5d0", gridcolor="#ecebe7")
    return "<div class='fig'>" + fig.to_html(full_html=False, include_plotlyjs=False,
                                             config={"displaylogo": False, "responsive": True}) + "</div>"


def section(id_, title, body, intro=""):
    intro = f"<p class='intro'>{intro}</p>" if intro else ""
    return f"<section id='{id_}'><h2>{title}</h2>{intro}{body}</section>"


def tile(value, caption, neg=False):
    return f"<div class='tile'><div class='v{' neg' if neg else ''}'>{value}</div><div class='c'>{caption}</div></div>"


# --------------------------------------------------------------------------- #
def _equity_figs(R) -> str:
    out = []
    for a, df in R["curves"].items():
        fig = go.Figure()
        cols = [c for c in df.columns if c != "Buy & hold"]
        for i, c in enumerate(cols):
            y = df[c].where(df[c] > 0)
            fig.add_trace(go.Scatter(x=df.index, y=y, name=c, line=dict(width=2 if i else 2.5, color=SERIES[i % 8]),
                                     hovertemplate="%{y:,.0f} $"))
        fig.add_trace(go.Scatter(x=df.index, y=df["Buy & hold"], name="Buy & hold",
                                 line=dict(width=2, color=BH_COLOR), hovertemplate="%{y:,.0f} $"))
        fig.update_layout(title=f"{a} — capital (échelle log, mode « arrêt à la ruine »)", yaxis_type="log",
                          yaxis_title="USD")
        out.append(fig_html(fig, 460))
    return "".join(out)


def _levn_heatmaps(df: pd.DataFrame, cfg, title) -> str:
    Ls, Ns = cfg["variants"]["leverages"], cfg["variants"]["n_tranches"]
    out = []
    full = df[df["period"] == "full"].copy()
    full["L"] = full["conf"].map(lambda c: json.loads(c)["leverage"])
    full["N"] = full["conf"].map(lambda c: json.loads(c)["n_tranches"])
    assets = list(dict.fromkeys(full["asset"]))
    for metric, name, scale in (("cagr", "CAGR", DIVERGING), ("max_dd", "Drawdown max", SEQ_RED),
                                ("n_ruins_reinject", "Ruines (réinjection)", SEQ_BLUE)):
        fig = make_subplots(rows=1, cols=len(assets), subplot_titles=assets, horizontal_spacing=0.06)
        for j, a in enumerate(assets):
            g = full[full["asset"] == a].pivot_table(index="L", columns="N", values=metric).reindex(index=Ls, columns=Ns)
            z = g.to_numpy(float)
            if metric == "cagr":
                txt = [[f"{v:+.0%}" for v in row] for row in z]
                zmin, zmax, zmid = -1, 1, 0
            elif metric == "max_dd":
                txt = [[f"{v:.0%}" for v in row] for row in z]
                zmin, zmax, zmid = -1, 0, None
            else:
                txt = [[f"{int(v)}" for v in row] for row in z]
                zmin, zmax, zmid = 0, max(1, np.nanmax(full[metric])), None
            fig.add_trace(go.Heatmap(z=z, x=[f"N={n}" for n in Ns], y=[f"x{l}" for l in Ls], text=txt,
                                     texttemplate="%{text}", colorscale=scale, zmin=zmin, zmax=zmax, zmid=zmid,
                                     showscale=(j == len(assets) - 1), hovertemplate=f"{a} %{{y}} %{{x}}<br>{name} : %{{text}}<extra></extra>"),
                          row=1, col=j + 1)
        fig.update_layout(title=f"{title} — {name} (période complète)", hovermode="closest")
        out.append(fig_html(fig, 330))
    return "".join(out)


def _rank_table(R, df, per, n=None):
    from .experiments import rank
    r = rank(df, per, R["config"])
    return table(r, ["label", "score", "cagr_mean", "cagr_min", "max_dd_worst", "sharpe_mean", "ruins_total",
                     "cycles_per_month"], max_rows=n)


def _dimension_block(R, stage, dim) -> str:
    df = R["stage2"]
    df = df[(df["stage"] == stage) & (df["dimension"] == dim)]
    if df.empty:
        return ""
    from .experiments import rank
    is_ = rank(df, "is", R["config"]).set_index("conf")
    oos = rank(df, "oos", R["config"]).set_index("conf")
    full = rank(df, "full", R["config"]).set_index("conf")
    j = is_[["label", "score", "cagr_mean", "max_dd_worst", "ruins_total", "cycles_per_month"]].join(
        oos[["score", "cagr_mean", "max_dd_worst", "ruins_total"]], rsuffix="_oos").join(
        full[["cagr_mean", "ruins_total"]], rsuffix="_full")
    j = j.rename(columns={"score": "Score IS", "cagr_mean": "CAGR moy. IS", "max_dd_worst": "Pire DD IS",
                          "ruins_total": "Ruines IS", "score_oos": "Score OOS", "cagr_mean_oos": "CAGR moy. OOS",
                          "max_dd_worst_oos": "Pire DD OOS", "ruins_total_oos": "Ruines OOS",
                          "cagr_mean_full": "CAGR moy. complet", "ruins_total_full": "Ruines complet"})
    for c in ("CAGR moy. IS", "CAGR moy. OOS", "CAGR moy. complet"):
        PCT_COLS.add(c)
    for c in ("Pire DD IS", "Pire DD OOS"):
        PCT_COLS.add(c)
    return table(j.reset_index(drop=True))


def _wf_block(R) -> str:
    wf = R["walk_forward"]
    w = wf["windows"]
    if w.empty:
        return "<p>Pas de fenêtre walk-forward.</p>"
    sel = w[w["strategy"] == "walk_forward"].drop_duplicates(["window_start"])[
        ["window_start", "train_end", "test_end", "label", "train_score"]]
    piv = w.pivot_table(index=["train_end", "asset"], columns="strategy", values="test_return").reset_index()
    for c in piv.columns:
        if c not in ("train_end", "asset"):
            PCT_COLS.add(c)
    figs = []
    for a in sorted(w["asset"].unique()):
        fig = go.Figure()
        for i, (name, curves) in enumerate(wf["curves"].items()):
            s = curves.get(a)
            if s is None or s.empty:
                continue
            fig.add_trace(go.Scatter(x=s.index, y=s.where(s > 0), name=name, line=dict(width=2, color=SERIES[i])))
        fig.update_layout(title=f"{a} — capital chaîné sur les fenêtres de test (hors échantillon)", yaxis_type="log")
        figs.append(fig_html(fig, 380))
    summ = w.groupby(["strategy", "asset"]).agg(test_windows=("test_return", "size"),
                                                 median_test_return=("test_return", "median"),
                                                 worst_test_return=("test_return", "min"),
                                                 ruins=("test_ruins", "sum"), final=("equity_end", "last")).reset_index()
    PCT_COLS.update({"median_test_return", "worst_test_return"})
    stab = sel["label"].value_counts().rename_axis("label").reset_index(name="fenêtres sélectionnées")
    return ("<h3>Configuration choisie à chaque fenêtre</h3>" + table(sel) +
            "<h3>Stabilité de la sélection</h3>" + table(stab) +
            "<h3>Synthèse hors échantillon (fenêtres de test chaînées)</h3>" + table(summ) +
            "".join(figs) + "<h3>Rendement par fenêtre de test</h3>" + table(piv))


def _vol_block(R) -> str:
    cfg = R["config"]
    vy = R["vol_yearly"]
    parts = []
    # 1. volatilité réalisée par année
    fig = go.Figure()
    for a, g in vy[vy["days"] >= 60].groupby("asset"):
        fig.add_trace(go.Scatter(x=g["year"], y=g["vol_daily_ann"], name=a, mode="lines+markers",
                                 line=dict(width=2, color=ASSET_COLOR.get(a)), marker=dict(size=8),
                                 hovertemplate="%{y:.0%}"))
    fig.update_layout(title="Volatilité réalisée annualisée par année (rendements journaliers)", yaxis_tickformat=".0%")
    parts.append(fig_html(fig, 380))
    fig = go.Figure()
    for a in R["vol_rolling"].columns:
        s = R["vol_rolling"][a].dropna()
        fig.add_trace(go.Scatter(x=s.index, y=s, name=a, line=dict(width=2, color=ASSET_COLOR.get(a)),
                                 hovertemplate="%{y:.0%}"))
    fig.update_layout(title="Volatilité réalisée glissante sur 365 jours", yaxis_tickformat=".0%")
    parts.append(fig_html(fig, 380))
    fig = go.Figure()
    for a, g in vy[vy["days"] >= 60].groupby("asset"):
        fig.add_trace(go.Bar(x=g["year"], y=g["max_dd"], name=a, marker_color=ASSET_COLOR.get(a),
                             hovertemplate="%{y:.0%}"))
    fig.update_layout(title="Drawdown maximal à l'intérieur de chaque année", yaxis_tickformat=".0%", barmode="group",
                      bargap=0.25, bargroupgap=0.05)
    parts.append(fig_html(fig, 380))
    parts.append("<h3>Tableau annuel</h3>" + table(vy[["asset", "year", "days", "vol_daily_ann", "vol_hourly_ann",
                                                         "max_dd", "return", "worst_day"]]))
    parts.append("<h3>Test de tendance (années ≥ 180 jours)</h3><p class='muted'>Pente : variation par an de la vol "
                 "annualisée (ou du DD max). Kendall τ < 0 avec p < 0,05 serait une baisse statistiquement "
                 "significative.</p>" + table(R["vol_trend"]))
    return "".join(parts)


def _breach_block(R) -> str:
    cfg = R["config"]
    b = R["breach"]
    th = R["thresholds"].copy()
    parts = ["<h3>Seuils de liquidation de chaque configuration</h3><p class='muted'>Chute absorbable depuis la "
             "première entrée, avec MMR et marge de sécurité (et en théorie pure).</p>" +
             table(th.assign(config=th["leverage"].map(lambda x: f"x{x}") + " N" + th["n_tranches"].astype(str))[
                 ["config", "threshold", "threshold_theory"]])]
    overall = b[b["year"] == 0].copy()
    overall["config"] = "x" + overall["leverage"].astype(int).astype(str) + " N" + overall["n_tranches"].astype(int).astype(str)
    piv = overall.pivot_table(index=["asset", "config"], columns="horizon_m", values="freq").reset_index()
    piv.columns = [f"{c} mois" if isinstance(c, (int, np.integer)) else c for c in piv.columns]
    for c in piv.columns:
        if "mois" in str(c):
            PCT_COLS.add(c)
    parts.append("<h3>Fréquence historique de franchissement (toutes années)</h3><p class='muted'>Part des dates de "
                 "départ dont la pire chute ultérieure sur l'horizon dépasse le seuil de liquidation.</p>" + table(piv))
    for hm in cfg["volatility"]["horizons_months"]:
        fig = make_subplots(rows=1, cols=b["asset"].nunique(), subplot_titles=sorted(b["asset"].unique()),
                            horizontal_spacing=0.07)
        for j, a in enumerate(sorted(b["asset"].unique())):
            g = b[(b["asset"] == a) & (b["horizon_m"] == hm) & (b["year"] > 0)].copy()
            g["config"] = "x" + g["leverage"].astype(int).astype(str) + " N" + g["n_tranches"].astype(int).astype(str)
            p = g.pivot_table(index="config", columns="year", values="freq")
            order = sorted(p.index, key=lambda s: (int(s.split()[0][1:]), int(s.split()[1][1:])))
            p = p.reindex(order)
            fig.add_trace(go.Heatmap(z=p.to_numpy(), x=[str(c) for c in p.columns], y=p.index, zmin=0, zmax=1,
                                     colorscale=SEQ_BLUE, text=[[f"{v:.0%}" if np.isfinite(v) else "" for v in r]
                                                                for r in p.to_numpy()],
                                     texttemplate="%{text}", textfont=dict(size=9), showscale=(j == 0),
                                     hovertemplate=f"{a} %{{y}} %{{x}} : %{{text}}<extra></extra>"), row=1, col=j + 1)
        fig.update_layout(title=f"Fréquence de franchissement du seuil de liquidation par année — horizon {hm} mois",
                          hovermode="closest")
        parts.append(fig_html(fig, 420))
    wf = R["worst_fwd"]
    parts.append("<h3>Pire chute ultérieure observée par année de départ</h3>" + table(wf))
    return "".join(parts)


def _regime_block(R) -> str:
    rg = R["regimes"]
    parts = ["<p class='muted'>Cycles simulés en mode réinjection sur tout l'historique, classés selon le quartile de "
             "volatilité réalisée sur 30 jours au départ du cycle (Q1 = calme, Q4 = agité). "
             "« Croissance / an » = croissance composée du capital attribuable aux cycles de ce régime, rapportée "
             "au temps passé dans ce régime.</p>"]
    parts.append(table(rg[["label", "asset", "regime", "vol_range", "n_cycles", "cycles_per_month", "avg_ret",
                           "win_rate", "avg_tranches", "avg_days", "ruins", "growth_per_year"]]))
    ys = R["yearly_strategy"].dropna(subset=["vol_daily_ann"])
    rows = []
    for (lab, a), g in ys.groupby(["label", "asset"]):
        if len(g) >= 4:
            rho, p = stats.spearmanr(g["vol_daily_ann"], g["strategy_return"])
            rows.append({"label": lab, "asset": a, "années": len(g), "rho_spearman": rho, "p_value": p})
    parts.append("<h3>Rendement annuel de la stratégie vs volatilité de l'année</h3><p class='muted'>ρ > 0 : la "
                 "stratégie gagne plus les années volatiles ; ρ < 0 : elle gagne plus les années calmes.</p>" +
                 table(pd.DataFrame(rows)))
    first = ys["label"].iloc[0] if len(ys) else None
    fig = go.Figure()
    for i, lab in enumerate(ys["label"].unique()[:4]):
        g = ys[ys["label"] == lab]
        fig.add_trace(go.Scatter(x=g["vol_daily_ann"], y=g["strategy_return"].clip(lower=-1), mode="markers+text",
                                 name=lab, marker=dict(size=10, color=SERIES[i], line=dict(color="#fcfcfb", width=2)),
                                 text=g["asset"] + " " + g["year"].astype(str), textposition="top center",
                                 textfont=dict(size=9, color="#52514e"),
                                 hovertemplate="vol %{x:.0%} — rendement %{y:.0%}<extra>%{text}</extra>"))
    fig.update_layout(title="Rendement annuel (mode réinjection) vs volatilité annuelle", xaxis_tickformat=".0%",
                      yaxis_tickformat=".0%", hovermode="closest", xaxis_title="Volatilité annualisée",
                      yaxis_title="Rendement de la stratégie")
    parts.append(fig_html(fig, 480))
    parts.append(table(ys[["label", "asset", "year", "vol_daily_ann", "max_dd", "strategy_return"]]))
    return "".join(parts)


def _stress_block(R) -> str:
    s = R["stress"]
    if s.empty:
        return "<p>Aucun épisode.</p>"
    ep = s.drop_duplicates(["asset", "episode", "mode"])[["asset", "episode", "mode", "scale", "sigma_episode",
                                                           "sigma_pre", "sigma_now", "max_drop_peak_trough",
                                                           "max_drop_from_start"]]
    piv = s.pivot_table(index=["label", "asset", "episode"], columns="mode", values="ruined", aggfunc="first")
    piv = piv.map(lambda v: "RUINE" if v else "ok").reset_index()
    ret = s.pivot_table(index=["label", "asset", "episode"], columns="mode", values="return").reset_index()
    for c in ret.columns:
        PCT_COLS.add(c) if c not in ("label", "asset", "episode") else None
    return ("<h3>Épisodes et facteurs d'échelle</h3><p class='muted'>A : log-rendements multipliés par "
            "σ(12 derniers mois) / σ(épisode). B : par σ(12 derniers mois) / σ(12 mois avant l'épisode) — "
            "même choc relatif, transposé dans le régime actuel.</p>" + table(ep) +
            "<h3>Ruine ?</h3>" + table(piv) + "<h3>Rendement sur l'épisode</h3>" + table(ret))


def _mc_block(R) -> str:
    if "mc" not in R:
        return "<p>Monte Carlo non exécuté.</p>"
    m = R["mc"]
    cfg = R["config"]["montecarlo"]
    raw = R["mc_raw"]
    fig = go.Figure()
    for i, (lab, g) in enumerate(raw.groupby("label")):
        fig.add_trace(go.Box(y=g["ret_end"].clip(lower=-1), x=g["asset"], name=lab, marker_color=SERIES[i % 8],
                             boxpoints=False))
    fig.update_layout(title=f"Distribution du rendement à {cfg['horizon_years']} ans (chemins rééchantillonnés)",
                      boxmode="group", yaxis_tickformat=".0%", yaxis_type="linear", hovermode="closest")
    return (f"<p class='muted'>{len(raw['seed'].unique())} chemins par actif, blocs de {cfg['block_days']} jours tirés "
            f"dans l'historique 1h depuis {cfg['start']}, horizon {cfg['horizon_years']} ans, départ à partir de la "
            "dernière bougie réelle.</p>" +
            table(m[["label", "asset", "p_ruin_1y", "p_ruin_3y", "median_ret_1y", "median_ret_3y", "p5_ret_3y",
                     "p_loss_3y", "median_max_dd", "median_bh_3y", "n_paths"]]) + fig_html(fig, 460))


def _tranche_block(R) -> str:
    fig = go.Figure()
    keys = list(R["tranche_dist"].keys())
    labs = list(dict.fromkeys(k[1] for k in keys))
    out = []
    for lab in labs[:3]:
        fig = go.Figure()
        for a in ("BTC", "ETH", "SOL"):
            s = R["tranche_dist"].get((a, lab))
            if s is None:
                continue
            fig.add_trace(go.Bar(x=s.index, y=s / max(1, s.sum()), name=a, marker_color=ASSET_COLOR[a],
                                 hovertemplate="%{x} tranches : %{y:.1%}"))
        fig.update_layout(title=f"Répartition du nombre de tranches remplies par cycle — {lab}", barmode="group",
                          yaxis_tickformat=".0%", yaxis_type="log", xaxis_title="Tranches remplies",
                          bargap=0.25, bargroupgap=0.05)
        out.append(fig_html(fig, 340))
    return "".join(out)


def _highlights(R) -> str:
    s1 = R["stage1"]
    r3 = R["rank3_is"]
    best = r3.iloc[0]
    oos = R["rank3_oos"].set_index("conf")
    bo = oos.loc[best["conf"]] if best["conf"] in oos.index else None
    full = R["rank3_full"].set_index("conf").loc[best["conf"]]
    ref_full = s1[s1["period"] == "full"]
    tiles = [
        tile(f"{int(ref_full['n_ruins_reinject'].sum())}", "ruines de la référence (x5 N10) sur l'historique, 3 actifs",
             neg=True),
        tile(html.escape(best["label"]), "meilleure combinaison (classement IS)"),
        tile(f"{full['cagr_mean']:+.0%}", "CAGR moyen de cette combinaison, période complète", full["cagr_mean"] < 0),
        tile(f"{full['max_dd_worst']:.0%}", "pire drawdown (période complète)", True),
        tile(f"{int(full['ruins_total'])}", "ruines (période complète, mode réinjection)", full["ruins_total"] > 0),
    ]
    if bo is not None:
        tiles.append(tile(f"{bo['cagr_mean']:+.0%}", "CAGR moyen hors échantillon (2024 →)", bo["cagr_mean"] < 0))
    return "<div class='tiles'>" + "".join(tiles) + "</div>"


CSS = """
:root{--bg:#f7f7f5;--surface:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--muted:#8a8984;--line:#e4e3de;--neg:#b52b2b;
--accent:#2a78d6;color-scheme:light}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 Inter,"Segoe UI",system-ui,sans-serif}
header{background:var(--surface);border-bottom:1px solid var(--line);padding:28px 16px}
header .in,main{max-width:1240px;margin:0 auto}main{padding:0 16px 80px}
h1{font-size:26px;margin:0 0 6px}h2{font-size:20px;margin:40px 0 10px;padding-top:12px;border-top:1px solid var(--line)}
h3{font-size:15px;margin:24px 0 8px;color:var(--ink2)}.intro{color:var(--ink2);max-width:900px}.muted{color:var(--muted);font-size:13px}
nav{display:flex;flex-wrap:wrap;gap:6px 14px;margin-top:14px}nav a{color:var(--accent);text-decoration:none;font-size:13px}
.tbl{overflow-x:auto;margin:8px 0 16px;background:var(--surface);border:1px solid var(--line);border-radius:8px}
table{border-collapse:collapse;width:100%;font-size:12.5px;font-variant-numeric:tabular-nums}
th{position:sticky;top:0;background:#f0efec;text-align:left;font-weight:600;padding:7px 9px;white-space:nowrap;border-bottom:1px solid var(--line)}
td{padding:6px 9px;border-bottom:1px solid #efeee9;white-space:nowrap}tr.hl td{background:#eef4fc}
td.neg{color:var(--neg)}.fig{background:var(--surface);border:1px solid var(--line);border-radius:8px;margin:12px 0;padding:4px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px;margin:18px 0}
.tile{background:var(--surface);border:1px solid var(--line);border-radius:8px;padding:14px}
.tile .v{font-size:20px;font-weight:650;word-break:break-word}.tile .v.neg{color:var(--neg)}.tile .c{color:var(--ink2);font-size:12.5px;margin-top:4px}
.concl{background:var(--surface);border:1px solid var(--line);border-left:4px solid var(--accent);border-radius:8px;padding:6px 22px 14px}
.concl h3{color:var(--ink)}.warn{border-left-color:#eb6834}code{background:#f0efec;padding:1px 5px;border-radius:4px}
ul{padding-left:20px}li{margin:3px 0}
"""


def build_report(cfg: dict) -> str:
    R = load_results(cfg)
    C = R["config"]
    s1 = R["stage1"]
    metric_cols = ["asset", "period", "total_return", "cagr", "bh_cagr", "max_dd", "bh_max_dd", "sharpe", "sortino",
                   "calmar", "n_cycles", "cycles_per_month", "avg_cycle_days", "max_cycle_days", "time_in_position",
                   "worst_cycle", "avg_tranches", "max_tranches", "n_ruins", "n_ruins_reinject",
                   "ruin_dates_reinject", "fees", "funding"]
    body = []
    body.append(section("synthese", "Synthèse", _highlights(R) + _conclusion_html(cfg, R)))
    hyp = f"""<ul>
<li>Données : bougies spot Binance (data.binance.vision) — {', '.join(f'{a} {v[0][:10]} → {v[1][:10]}' for a, v in R['data_range'].items())}. Simulation en {C['simulation']['timeframe']}, indicateurs de fond en journalier reconstruit (UTC).</li>
<li>Frais : {C['costs']['fee_limit']:.2%} par ordre limite (tranches 2..N, TP), {C['costs']['fee_market']:.2%} au marché (tranche 1, stop suiveur). Slippage marché {C['costs']['slippage_market']:.2%}, liquidation {C['costs']['slippage_liquidation']:.1%}.</li>
<li>Funding : historique Binance USDT-M réparti à l'heure (lissé à l'heure ; approximation du funding Bybit) ; avant l'historique, {C['costs']['funding_default_annual']:.0%}/an payé par les longs.</li>
<li>Liquidation : <code>prix_liq = (coût_total − marge_totale) / (quantité_totale × (1 − MMR))</code>, MMR {C['costs']['maintenance_margin_rate']:.1%}. Placement des tranches avec la marge des tranches remplies ; liquidation effective au niveau du compte en marge croisée (capital du cycle − frais − funding), identique à la formule après la dernière tranche.</li>
<li>Ordre intra-bougie le plus défavorable : ouverture → bas → haut → clôture ; aucun TP dans une bougie où une tranche vient d'être remplie ; ordres limites remplis uniquement si le prix les traverse strictement.</li>
<li>Indicateurs calculés uniquement sur des bougies clôturées (décalage d'une bougie de leur propre unité de temps).</li>
<li>Ruine : tout le capital du cycle est perdu. Mode « arrêt » pour les courbes et rendements ; mode « réinjection » (capital initial réinjecté) pour compter et dater toutes les ruines.</li>
<li>IS = jusqu'au {C['validation']['in_sample_end'][:10]}, OOS = depuis le {C['validation']['out_sample_start']}. Sélection des meilleures options toujours faite sur l'IS. Score = Calmar {'minimum' if C['selection'].get('aggregate','min')=='min' else 'médian'} sur les 3 actifs (plafonné à 10) − {C['selection']['ruin_penalty']:.0f} × nombre total de ruines (mode réinjection).</li>
</ul>"""
    body.append(section("hypotheses", "Hypothèses de simulation", hyp))
    body.append(section("etape1", "Étape 1 — configuration de référence",
                        table(s1, metric_cols) + _tranche_block(R),
                        "D1 (−2 % depuis la clôture 1h précédente), TP net 2 % du capital du cycle, x5, 10 tranches."))
    s2 = []
    for stage, title in (("2", "autour de la référence (x5 N10)"),
                         ("2bis", f"autour de l'ancre x{R['anchor']['leverage']} N{R['anchor']['n_tranches']}")):
        for dim, name in (("lev_n", "Levier × tranches"), ("trigger", "Déclencheurs"), ("tp", "Take profit")):
            blk = _dimension_block(R, stage, dim)
            if blk:
                s2.append(f"<h3>{name} — {title}</h3>{blk}")
    bo = R["best_options"]
    s2.append("<p><b>Options retenues pour l'étape 3 (classement IS) :</b> déclencheurs "
              + ", ".join(html.escape(json.dumps(t)) for t in bo["trigger"]) + " ; TP "
              + ", ".join(html.escape(json.dumps(t)) for t in bo["tp"]) + " ; levier × tranches "
              + ", ".join(f"x{L} N{N}" for L, N in bo["lev_n"]) + ".</p>")
    body.append(section("etape2", "Étape 2 — une dimension à la fois", "".join(s2),
                        "Chaque tableau fait varier une seule dimension. Le classement se fait sur l'IS ; les colonnes "
                        "OOS servent uniquement à vérifier la tenue hors échantillon."))
    r3 = R["rank3_is"]
    oos = R["rank3_oos"].set_index("conf")
    full = R["rank3_full"].set_index("conf")
    j = r3.set_index("conf")[["label", "score", "cagr_mean", "max_dd_worst", "ruins_total"]].join(
        oos[["score", "cagr_mean", "max_dd_worst", "ruins_total"]], rsuffix="_oos").join(
        full[["cagr_mean", "max_dd_worst", "ruins_total"]], rsuffix="_full").reset_index(drop=True)
    j.columns = ["label", "Score IS", "CAGR moy. IS", "Pire DD IS", "Ruines IS", "Score OOS", "CAGR moy. OOS",
                 "Pire DD OOS", "Ruines OOS", "CAGR moy. complet", "Pire DD complet", "Ruines complet"]
    PCT_COLS.update({"CAGR moy. complet", "Pire DD complet"})
    top_detail = R["stage3"][(R["stage3"]["period"] == "full") &
                             (R["stage3"]["conf"].isin(r3["conf"].head(5)))]
    body.append(section("etape3", "Étape 3 — combinaisons des meilleures options",
                        table(j, max_rows=30) + "<h3>Détail par actif des 5 premières (période complète)</h3>" +
                        table(top_detail, ["label"] + metric_cols)))
    body.append(section("courbes", "Courbes de capital vs buy & hold", _equity_figs(R),
                        "Référence et meilleures combinaisons (classement IS), période complète, mode « arrêt »."))
    body.append(section("levn", "Carte levier × tranches",
                        _levn_heatmaps(R["stage2"][(R["stage2"]["dimension"] == "lev_n") & (R["stage2"]["stage"] == "2")],
                                       C, "D1 / T1 2 %") +
                        _levn_heatmaps(R["levn_best"], C, f"{label(R['top_confs'][0]).rsplit('|', 1)[0]}")))
    col = R["collapse"]
    flagged = col[col["collapsed"]]
    agg = col.groupby("label").agg(actifs=("asset", "size"), effondrements=("collapsed", "sum"),
                                   cagr_is=("cagr_is", "mean"), cagr_oos=("cagr_oos", "mean")).reset_index() \
        .sort_values("effondrements", ascending=False)
    body.append(section("validation", "Validation hors échantillon et walk-forward",
                        "<h3>Configurations qui s'effondrent hors échantillon</h3><p class='muted'>Règles : CAGR IS > 0 "
                        "et OOS < 0 ; Sharpe OOS < 50 % du Sharpe IS ; ruine OOS alors qu'aucune en IS.</p>" +
                        table(agg, max_rows=40) + "<h3>Détail des signalements</h3>" +
                        table(flagged[["label", "asset", "cagr_is", "cagr_oos", "sharpe_is", "sharpe_oos",
                                       "n_ruins_reinject_is", "n_ruins_reinject_oos", "flags"]], max_rows=200) +
                        "<h2 style='border:0'>Walk-forward</h2>" +
                        f"<p class='muted'>Apprentissage {C['validation']['walk_forward']['train_months']} mois, test "
                        f"{C['validation']['walk_forward']['test_months']} mois, pas "
                        f"{C['validation']['walk_forward']['step_months']} mois ; sélection parmi les combinaisons de "
                        "l'étape 3 par le score agrégé sur les actifs disponibles.</p>" + _wf_block(R)))
    body.append(section("vol", "Volatilité : l'hypothèse de baisse testée",
                        "<h3>1. Volatilité réalisée et drawdowns par année</h3>" + _vol_block(R) +
                        "<h3>2. Pire chute ultérieure vs seuils de liquidation</h3>" + _breach_block(R) +
                        "<h3>3. Performance par régime de volatilité</h3>" + _regime_block(R) +
                        "<h3>4. Stress test « volatilité actuelle »</h3>" + _stress_block(R) +
                        "<h3>5. Monte Carlo (bootstrap par blocs depuis 2023)</h3>" + _mc_block(R)))
    ru = R["ruins"].sort_values(["label", "asset", "ruin_date"]) if len(R["ruins"]) else R["ruins"]
    body.append(section("ruines", "Événements de ruine (liquidations totales)",
                        table(ru, max_rows=500),
                        "Mode réinjection, période complète : référence, meilleures combinaisons et toute la grille "
                        "levier × tranches avec D1 / T1 2 %."))
    if "sens_15m" in R:
        s = R["sens_15m"]
        piv = s.pivot_table(index=["label", "asset"], columns="tf",
                            values=["cagr", "max_dd", "n_ruins_reinject", "n_cycles"]).round(4)
        piv.columns = [f"{a} {b}" for a, b in piv.columns]
        for c in piv.columns:
            if c.startswith(("cagr", "max_dd")):
                PCT_COLS.add(c)
        body.append(section("sens15", "Contrôle de sensibilité : 15 min vs 1 h",
                            table(piv.reset_index()),
                            "En 15 min, l'ambiguïté intra-bougie (bas avant haut) est 4 fois plus fine : un écart "
                            "important signalerait un résultat dépendant de l'hypothèse d'exécution."))
    nav = "".join(f"<a href='#{i}'>{t}</a>" for i, t in (
        ("synthese", "Synthèse"), ("hypotheses", "Hypothèses"), ("etape1", "Étape 1"), ("etape2", "Étape 2"),
        ("etape3", "Étape 3"), ("courbes", "Courbes"), ("levn", "Levier × tranches"), ("validation", "Validation"),
        ("vol", "Volatilité"), ("ruines", "Ruines"), ("sens15", "15 min")))
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    doc = f"""<!doctype html><html lang="fr"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{"Backtest des dixièmes" + (" depuis " + str(C["simulation"]["start"])[:4] if C["simulation"].get("start") else "")}</title><style>{CSS}</style><script>{get_plotlyjs()}</script></head><body>
<header><div class="in"><h1>Backtest de la stratégie des « dixièmes »{" — depuis " + str(C["simulation"]["start"]) if C["simulation"].get("start") else ""}</h1>
<div class="muted">DCA à effet de levier en position globale — BTC, ETH, SOL — généré le {now} (calcul : {R.get('elapsed_s', 0):.0f} s)</div>
<nav>{nav}</nav></div></header><main>{''.join(body)}</main></body></html>"""
    path = resolve(cfg["runtime"]["report_path"])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(doc, encoding="utf-8")
    return str(path)


def _conclusion_html(cfg, R) -> str:
    p = resolve(cfg["runtime"].get("conclusion_path", "reports/conclusion.html"))
    if p.exists():
        return p.read_text(encoding="utf-8")
    return "<p class='muted'>(Pas de conclusion rédigée : ajouter reports/conclusion.html.)</p>"
