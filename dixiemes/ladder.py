"""Formules de base : liquidation, échelle des tranches, take profit.

Ces fonctions sont compilées avec numba et appelées telles quelles par le
moteur ; les tests unitaires portent donc sur le même code que la simulation.

Notations
---------
m        marge d'une tranche = capital du cycle / N
L        levier ; notionnel d'une tranche = L × m
cost     somme des notionnels payés (quantité × prix d'exécution)
margin   marge totale des tranches remplies (k × m)
qty      quantité totale détenue
mmr      taux de marge de maintenance
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def liquidation_price(cost, margin, qty, mmr):
    """prix_liq = (coût_total − marge_totale) / (quantité_totale × (1 − mmr))."""
    if qty <= 0.0:
        return 0.0
    return (cost - margin) / (qty * (1.0 - mmr))


@njit(cache=True)
def account_liquidation_price(cost, capital, fees, funding, qty, mmr):
    """Liquidation en marge croisée : le collatéral est le capital du cycle,
    diminué des frais et du funding payés. Égale à liquidation_price()
    une fois toutes les tranches remplies (marge = capital du cycle)."""
    return liquidation_price(cost, capital - fees - funding, qty, mmr)


@njit(cache=True)
def build_ladder(entry_price, capital, leverage, n_tranches, mmr, safety):
    """Niveaux des tranches placés dès l'ouverture du cycle.

    La tranche 1 est exécutée à `entry_price` ; la tranche k+1 est placée à
    liq_k × (1 + safety), où liq_k est la liquidation de la position globale
    formée des tranches 1..k (formule de liquidation_price).

    Retourne (prix, quantités, liquidations théoriques après chaque tranche).
    """
    m = capital / n_tranches
    notional = leverage * m
    prices = np.empty(n_tranches)
    qtys = np.empty(n_tranches)
    liqs = np.empty(n_tranches)
    cost = 0.0
    qty = 0.0
    p = entry_price
    for k in range(n_tranches):
        prices[k] = p
        q = notional / p
        qtys[k] = q
        cost += notional
        qty += q
        liqs[k] = liquidation_price(cost, (k + 1) * m, qty, mmr)
        p = liqs[k] * (1.0 + safety)
    return prices, qtys, liqs


@njit(cache=True)
def absorbable_drop(leverage, n_tranches, mmr=0.0, safety=0.0):
    """Chute absorbable depuis la première entrée = 1 − liq_N / prix_entrée."""
    _, _, liqs = build_ladder(1.0, 1.0, leverage, n_tranches, mmr, safety)
    return 1.0 - liqs[n_tranches - 1]


@njit(cache=True)
def tp_price_for_net(qty, cost, fees, funding, target_net, fee_exit):
    """Prix de sortie (ordre limite) donnant un résultat NET du cycle = target_net.

    net = qty·P·(1 − fee_exit) − cost − frais payés − funding payé
    """
    if qty <= 0.0:
        return np.inf
    return (cost + fees + funding + target_net) / (qty * (1.0 - fee_exit))


@njit(cache=True)
def net_pnl_at(price, qty, cost, fees, funding, fee_exit):
    """Résultat net du cycle si l'on sortait à `price` (frais de sortie inclus)."""
    return qty * price * (1.0 - fee_exit) - cost - fees - funding


@njit(cache=True)
def degressive_target(initial, reduction, filled, floor):
    """T3 : cible = max(plancher, cible_initiale − réduction × (tranches_remplies − 1))."""
    return max(floor, initial - reduction * (filled - 1))


# --------------------------------------------------------------------------- #
# Versions génériques long / short (s = +1 long, s = −1 short)
#
# Short (contrat linéaire USDT) : on vend `qty` ; « cost » désigne alors le
# produit des ventes. Équité = marge − frais − funding + s × (qty × prix − cost).
#   long  : liq = (cost − marge) / (qty × (1 − MMR))
#   short : liq = (cost + marge) / (qty × (1 + MMR))
# Les tranches suivantes sont placées à liq_k × (1 + s × marge_de_sécurité),
# c'est-à-dire juste avant la liquidation dans le sens adverse.
# --------------------------------------------------------------------------- #
@njit(cache=True)
def liquidation_price_side(cost, margin, qty, mmr, s):
    if qty <= 0.0:
        return 0.0 if s > 0 else np.inf
    return (cost - s * margin) / (qty * (1.0 - s * mmr))


@njit(cache=True)
def build_ladder_side(entry_price, capital, leverage, n_tranches, mmr, safety, s):
    """Échelle long (s=+1) ou short miroir (s=−1).

    La tranche k+1 est placée à liq_k × (1 + s × safety) : légèrement AVANT la
    liquidation dans le sens adverse (au-dessus de liq en long, en dessous de liq
    en short, le prix montant vers liq).
    """
    m = capital / n_tranches
    notional = leverage * m
    prices = np.empty(n_tranches)
    qtys = np.empty(n_tranches)
    liqs = np.empty(n_tranches)
    cost = 0.0
    qty = 0.0
    p = entry_price
    for k in range(n_tranches):
        prices[k] = p
        q = notional / p
        qtys[k] = q
        cost += notional
        qty += q
        liqs[k] = liquidation_price_side(cost, (k + 1) * m, qty, mmr, s)
        p = liqs[k] * (1.0 + s * safety)
    return prices, qtys, liqs


@njit(cache=True)
def absorbable_move(leverage, n_tranches, mmr=0.0, safety=0.0, s=1):
    """Mouvement adverse absorbable depuis la 1re entrée : baisse (long, > 0) ou hausse (short, > 0)."""
    _, _, liqs = build_ladder_side(1.0, 1.0, leverage, n_tranches, mmr, safety, s)
    return s * (1.0 - liqs[n_tranches - 1])


@njit(cache=True)
def tp_price_side(qty, cost, fees, funding, target_net, fee_exit, s):
    """Prix de sortie donnant un résultat net = target_net.
    net = s × (qty × P − cost) − qty × P × fee_exit − frais − funding."""
    if qty <= 0.0:
        return np.inf if s > 0 else 0.0
    return (target_net + fees + funding + s * cost) / (qty * (s - fee_exit))


@njit(cache=True)
def net_pnl_side(price, qty, cost, fees, funding, fee_exit, s):
    return s * (qty * price - cost) - qty * price * fee_exit - fees - funding


# --------------------------------------------------------------------------- #
# Spot sur marge croisée (compte unifié Bybit)
#
# Long : le compte détient qté SOL (valeur V = qté × P, décote cr) et un solde
# USDC = C − coût − frais − intérêts, négatif dès que C est dépensé (dette D).
# Taux de marge de maintien du compte = mmr_emprunt × D / (cr × V − D) ;
# liquidation quand il atteint θ  =>  P = D (1 + mmr_emprunt/θ) / (cr × qté).
# C'est la formule long ci-dessus avec 1 − MMR_eff = cr / (1 + mmr_emprunt/θ).
# Short : on emprunte du SOL (dette qté × P, MM = mmr × qté × P), collatéral USDC
# (cr = 1) = C + produit − frais − intérêts  =>  formule short avec MMR_eff = mmr/θ.
# --------------------------------------------------------------------------- #
def spot_margin_mmr(borrow_mmr: float, collateral_ratio: float, threshold: float) -> tuple[float, float]:
    """MMR équivalents (long, short) de la liquidation spot sur marge."""
    return 1.0 - collateral_ratio / (1.0 + borrow_mmr / threshold), borrow_mmr / threshold
