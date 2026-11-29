"""Figures du README (versions claire et sombre) -> docs/img/.

    python docs/figures.py

Prérequis : données téléchargées (python -m dixiemes download) et
results_2022_09/best_grid_hist.csv (python -m dixiemes best --config config/depuis_sept2022.yaml).
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs" / "img"

# Palette de référence (emplacements 1 et 2, rampe bleue séquentielle), surfaces GitHub.
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7",
              "axis": "#c2c2c2", "s1": "#257de0", "s2": "#f47230", "bench": "#8a8a8a",
              "ramp": ["#f3f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]},
    "dark": {"surface": "#0d1117", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#262b33",
             "axis": "#474747", "s1": "#338ced", "s2": "#e76624", "bench": "#8a8a8a",
             "ramp": ["#1a2230", "#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#cce3fd"]},
}
FONT = ["Segoe UI", "DejaVu Sans", "sans-serif"]


def fr_num(x: float, dec: int = 0) -> str:
    s = f"{x:,.{dec}f}".replace(",", " ").replace(".", ",")
    return s


def style(t: dict) -> None:
    plt.rcParams.update({
        "font.family": FONT, "font.size": 10, "axes.facecolor": t["surface"], "figure.facecolor": t["surface"],
        "savefig.facecolor": t["surface"], "text.color": t["ink"], "axes.labelcolor": t["ink2"],
        "xtick.color": t["ink2"], "ytick.color": t["ink2"], "axes.edgecolor": t["axis"],
        "axes.grid": True, "grid.color": t["grid"], "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "xtick.major.size": 0, "ytick.major.size": 0, "legend.frameon": False,
    })


def title(fig, t, main: str, sub: str) -> None:
    fig.text(0.012, 0.975, main, fontsize=13, fontweight="bold", color=t["ink"], va="top")
    fig.text(0.012, 0.915, sub, fontsize=9.5, color=t["ink2"], va="top")


# ---------------------------------------------------------------- 1. équité
def equity_data() -> pd.DataFrame:
    from dixiemes.backtest import run
    from dixiemes.bull import regime_definitions
    from dixiemes.config import load_config
    from dixiemes.experiments import load_markets
    from dixiemes.production import PROD, REGIME
    from dixiemes.switch import side_arrays

    cfg = load_config(ROOT / "config" / "depuis_sept2022.yaml")
    cfg["data"]["assets"] = {a: cfg["data"]["assets"][a] for a in ("SOL", "BTC")}
    mds = load_markets(cfg)
    defs = {d["name"]: d for d in regime_definitions(cfg, mds)}
    md = mds["SOL"]
    sides = side_arrays(defs[REGIME], md)["long"]
    no_at = copy.deepcopy(PROD)
    no_at.pop("anti_top")
    eq = run(md, PROD, cfg, reinject=False, sides=sides).equity
    eq2 = run(md, no_at, cfg, reinject=False, sides=sides).equity
    close = md.df["close"].reindex(eq.index)
    cap0 = float(cfg["simulation"]["initial_capital"])
    df = pd.DataFrame({"prod": eq, "no_at": eq2, "hold": cap0 * close / close.iloc[0]})
    dd = df / df.cummax() - 1  # baisses calculées en horaire, puis pire valeur du jour
    day = df.resample("1D").last().dropna()
    return day.join(dd.resample("1D").min().add_prefix("dd_"), how="left")


def fig_equity(df: pd.DataFrame, t: dict, path: Path) -> None:
    style(t)
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(9, 5.6), sharex=True,
                                  gridspec_kw={"height_ratios": [2.4, 1], "hspace": 0.2})
    fig.subplots_adjust(left=0.085, right=0.83, top=0.84, bottom=0.07)
    title(fig, t, "Stratégie retenue : SOL x4 N10, filtre SMA 200 j BTC, demi-taille anti-sommet",
          "Équité depuis le 1er septembre 2022, 10 000 $ au départ, échelle logarithmique (perpétuel, frais 0,02 / 0,05 %)")
    series = [("hold", "SOL détenu (spot)", t["bench"], 1.3), ("no_at", "Sans demi-taille", t["s2"], 1.4),
              ("prod", "Stratégie retenue", t["s1"], 2.0)]  # la stratégie retenue est tracée en dernier
    for col, lab, c, lw in series:
        ax.plot(df.index, df[col], color=c, lw=lw, solid_capstyle="round")
        ax2.plot(df.index, df["dd_" + col] * 100, color=c, lw=lw if col == "prod" else 1.1)
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{fr_num(v / 1000)} k$"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax.tick_params(which="minor", length=0)
    ax.set_yticks([5000, 10000, 20000, 50000])

    def spread(values: list[float], gap: float) -> list[float]:
        """Positions d'étiquettes triées de haut en bas, écartées d'au moins `gap`."""
        out = []
        for v in values:
            out.append(min(v, out[-1] - gap) if out else v)
        return out

    def label(axis, y, color, text):
        tr = axis.get_yaxis_transform()  # x en fraction d'axe, y en données
        axis.plot([1.015], [y], marker="o", ms=6, color=color, transform=tr, clip_on=False)
        axis.text(1.035, y, text, transform=tr, color=t["ink"], fontsize=8.5, va="center")

    # étiquettes directes en bout de courbe
    ends = sorted(((np.log10(df[c].iloc[-1]), c, lab, col) for c, lab, col, _ in series), reverse=True)
    for y, (_, c, lab, col) in zip(spread([e[0] for e in ends], 0.17), ends):
        v = df[c].iloc[-1]
        pct = (v / df[c].iloc[0] - 1) * 100
        label(ax, 10 ** y, col, f"{lab}\n{fr_num(v)} $ ({'+' if pct >= 0 else ''}{fr_num(pct)} %)")
    ax2.text(0.005, 1.04, "Baisse depuis le plus haut (bougies 1 h)", transform=ax2.transAxes,
             color=t["ink2"], fontsize=9, va="bottom")
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f} %"))
    ax2.set_ylim(-100, 5)
    ax2.set_yticks([-100, -50, 0])
    ax2.axhline(0, color=t["axis"], lw=0.8)
    worst = sorted(((df["dd_" + c].min() * 100, col) for c, _, col, _ in series), reverse=True)
    for y, (v, col) in zip(spread([w[0] for w in worst], 11), worst):
        label(ax2, y, col, f"pire {fr_num(v)} %")
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 2. échelle
def fig_ladder(t: dict, path: Path) -> None:
    ref = json.loads((ROOT / "bot_spec" / "reference_vecteurs.json").read_text(encoding="utf-8"))
    e = ref["echelle_entree_100_capital_10000"]
    price, qty, liq = map(np.array, (e["prix"], e["quantites"], e["liquidation_formule_apres_k_tranches"]))
    k = np.arange(1, len(price) + 1)
    avg = np.cumsum(price * qty) / np.cumsum(qty)
    style(t)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    fig.subplots_adjust(left=0.08, right=0.8, top=0.8, bottom=0.12)
    title(fig, t, "L'échelle des dixièmes : x4, 10 tranches, entrée à 100",
          "Chaque tranche est posée 0,5 % au-dessus de la liquidation de la position déjà formée")
    ax.step(k, liq, where="post", color=t["ink2"], lw=1.4, ls=(0, (4, 3)))
    ax.plot(k, avg, color=t["s2"], lw=2, marker="o", ms=5, mec=t["surface"], mew=1.5)
    ax.plot(k, price, color=t["s1"], lw=0, marker="o", ms=8, mec=t["surface"], mew=2)
    for x, p in zip(k, price):
        ax.text(x, p + 2.2, fr_num(p, 1), ha="center", fontsize=8, color=t["ink2"])
    tr = ax.get_yaxis_transform()
    for y, col, kw, txt in ((avg[-1], t["s2"], {"marker": "o", "ms": 6}, f"Prix moyen ({fr_num(avg[-1], 1)})"),
                            (price[-1] + 2, t["s1"], {"marker": "o", "ms": 8}, "Prix d'achat de la tranche"),
                            (liq[-1] - 3, t["ink2"], {"marker": "_", "ms": 12, "mew": 1.6},
                             f"Liquidation ({fr_num(liq[-1], 1)})")):
        ax.plot([1.02], [y], color=col, transform=tr, clip_on=False, lw=0, **kw)
        ax.text(1.045, y, txt, transform=tr, color=t["ink"], fontsize=9, va="center")
    drop = ref["baisse_encaissable_avec_mmr_et_marge"] * 100
    ax.annotate("", xy=(10.75, liq[-1]), xytext=(10.75, 100),
                arrowprops={"arrowstyle": "<->", "color": t["ink2"], "lw": 1})
    ax.text(10.6, 70, f"baisse\nencaissable\n−{fr_num(drop, 1)} %", ha="right", fontsize=8.5, color=t["ink"])
    ax.set_xlim(0.5, 11)
    ax.set_xticks(k)
    ax.set_xlabel("Tranche remplie")
    ax.set_ylim(35, 108)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.set_ylabel("Prix")
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------- 3. survie
def survival_data() -> dict[str, pd.DataFrame]:
    g = pd.read_csv(ROOT / "results_2022_09" / "best_grid_hist.csv")
    g["levn"] = g["label"].str.extract(r"x(\d) N(\d+)").apply(tuple, axis=1)
    g["variant"] = g["label"].str.split(r" \| ").str[:2].str.join("|")
    out = {}
    for strat, name in (("Aucun filtre (long permanent)", "Long permanent"),
                        ("Long filtré — SMA 200 j [BTC]", "Long filtré par la SMA 200 j de BTC")):
        s = g[g["strategy"] == strat]
        ruins = s.groupby(["levn", "variant"])["n_ruins_reinject"].sum()
        surv = (ruins == 0).groupby(level=0).mean() * 100
        m = surv.rename("surv").rename_axis("levn").reset_index()
        m[["L", "N"]] = pd.DataFrame(m["levn"].tolist(), index=m.index).astype(int)
        out[name] = m.pivot(index="N", columns="L", values="surv")
    return out


def fig_survival(data: dict[str, pd.DataFrame], t: dict, path: Path) -> None:
    style(t)
    cmap = LinearSegmentedColormap.from_list("seq", t["ramp"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.9))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.72, bottom=0.14, wspace=0.18)
    title(fig, t, "Survie sur l'historique complet (BTC, ETH, SOL, 2017 → 2026)",
          "Part des 9 variantes déclencheur × TP sans aucune liquidation sur les trois actifs")
    for ax, (name, m) in zip(axes, data.items()):
        ax.grid(False)
        ax.imshow(m.values, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.values[i, j]
                dark_cell = (v >= 55) if t is THEMES["light"] else (v >= 45)
                ink = "#ffffff" if (dark_cell and t is THEMES["light"]) else ("#0b0b0b" if dark_cell else t["ink"])
                ax.text(j, i, f"{v:.0f} %", ha="center", va="center", fontsize=9.5, color=ink,
                        fontweight="bold" if v > 0 else "normal")
        # liseré de surface entre les cases
        ax.set_xticks(np.arange(m.shape[1] + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(m.shape[0] + 1) - 0.5, minor=True)
        ax.grid(which="minor", color=t["surface"], lw=2)
        ax.tick_params(which="minor", length=0)
        ax.set_xticks(range(m.shape[1]), [f"x{c}" for c in m.columns])
        ax.set_yticks(range(m.shape[0]), [f"N{r}" for r in m.index])
        ax.set_title(name, fontsize=10, color=t["ink"], loc="left", pad=8)
        ax.set_xlabel("Levier")
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0].set_ylabel("Tranches")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    eq = equity_data()
    surv = survival_data()
    for name, t in THEMES.items():
        fig_equity(eq, t, OUT / f"equite_{name}.png")
        fig_ladder(t, OUT / f"echelle_{name}.png")
        fig_survival(surv, t, OUT / f"survie_{name}.png")
    print("équité finale :", eq[["prod", "no_at", "hold"]].iloc[-1].round(0).to_dict())
    print("pire baisse :", eq[["dd_prod", "dd_no_at", "dd_hold"]].min().round(3).to_dict())
    print({k: v.to_dict() for k, v in surv.items()})


if __name__ == "__main__":
    main()
