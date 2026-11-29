"""Moteur de simulation bougie par bougie (compilé avec numba), long et short miroir.

Chaque cycle a un sens s = +1 (long) ou s = −1 (short), fixé à son ouverture.
Le chemin intra-bougie supposé est toujours le plus défavorable au cycle :
  long  : OUVERTURE -> BAS  -> HAUT -> CLÔTURE
  short : OUVERTURE -> HAUT -> BAS  -> CLÔTURE
On note « adverse » l'extrême défavorable (bas en long, haut en short) et
« favorable » l'autre.

Ordre de traitement dans une bougie, position ouverte :
  1. ouverture : coupure du régime (fermeture au marché), TP ou stop suiveur
     déjà franchis -> sortie au prix d'ouverture ;
  2. mouvement adverse : stop suiveur, puis tranches remplies une à une
     (strictement traversées), liquidation testée après chaque étape ;
  3. mouvement favorable : TP / activation du suiveur, UNIQUEMENT si aucune
     tranche n'a été remplie dans la bougie (on ne sait pas si l'extrême
     favorable est venu après le remplissage : on suppose que non) ;
  4. clôture : funding de la bougie (payé si s × taux > 0, reçu sinon), valorisation.
     Mode `borrow` (spot sur marge) : intérêts d'emprunt à la place du funding,
     cumulés dans la même variable. Long : dette en devise de cotation =
     coût + frais + intérêts − C (positive seulement après avoir dépensé C),
     au taux horaire brate2[0]. Short : dette = qté × clôture au taux brate2[1].

Une sortie et une nouvelle entrée ne peuvent pas avoir lieu dans la même bougie.
`sides[t]` indique le sens autorisé sur la bougie t (+1, −1 ou 0 = bot coupé).
Les paramètres de stratégie propres à chaque sens sont passés en tableaux de
taille 2 (indice 0 = long, 1 = short).
Capital du cycle : C = min(équité, `stake`) si `stake` > 0 (mise fixe, le surplus
est mis de côté hors du compte de marge et ne soutient pas la position), sinon
C = équité × `frac`. Un cycle long est ouvert avec C × `scale[t]` (filtre anti-sommet :
0 = entrée bloquée, y compris la réentrée D6 ; le reste du capital est mis de côté pour ce cycle).
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .ladder import build_ladder_side, degressive_target, liquidation_price_side, net_pnl_side, tp_price_side

EXIT_TP, EXIT_TRAIL, EXIT_RUIN, EXIT_END, EXIT_REGIME = 1, 2, 3, 4, 5
TP_FIXED, TP_ATR, TP_DEGRESSIVE = 0, 1, 2


@njit(cache=True)
def _tp_price(tp_mode, tp_a, tp_b, tp_floor, capital, qty, cost, fees, funding,
              filled, atr_fill, fee_lim, s):
    if tp_mode == TP_FIXED:
        return tp_price_side(qty, cost, fees, funding, tp_a * capital, fee_lim, s)
    if tp_mode == TP_ATR:
        be = tp_price_side(qty, cost, fees, funding, 0.0, fee_lim, s)
        tp = cost / qty + s * tp_a * atr_fill
        return be if s * (tp - be) < 0.0 else tp
    tgt = degressive_target(tp_a, tp_b, filled, tp_floor)
    return tp_price_side(qty, cost, fees, funding, tgt * capital, fee_lim, s)


@njit(cache=True, nogil=True)
def simulate(o, h, l, c, fund, lvl_long, lvl_short, atr_entry, atr_tp, atr_trail,
             start, end, capital0, frac, stake, reinject, sides, regime_exit, scale,
             lev2, ntr2, safety2, tp_mode2, tp_a2, tp_b2, tp_floor2, trail2, trail_m2, d6_k2,
             mmr2, fee_lim, fee_mkt, slip_mkt, slip_liq, lose_all, trail_floor, borrow, brate2):
    n = len(c)
    equity_curve = np.full(n, np.nan)
    in_pos = np.zeros(n, dtype=np.bool_)
    maxc = (end - start) + 2
    cy_start = np.zeros(maxc, dtype=np.int64)
    cy_end = np.zeros(maxc, dtype=np.int64)
    cy_filled = np.zeros(maxc, dtype=np.int64)
    cy_type = np.zeros(maxc, dtype=np.int64)
    cy_side = np.zeros(maxc, dtype=np.int64)
    cy_cap = np.zeros(maxc)
    cy_pnl = np.zeros(maxc)
    cy_fees = np.zeros(maxc)
    cy_fund = np.zeros(maxc)
    cy_entry = np.zeros(maxc)
    cy_exit = np.zeros(maxc)
    cy_mae = np.zeros(maxc)
    cy_eq_before = np.zeros(maxc)
    ncy = 0

    equity = capital0
    injected = capital0
    in_cycle = False
    last_exit = -1
    d6_armed = False
    d6_side = 0
    d6_level = 0.0
    # état du cycle
    s = 1
    k = 0
    C = 0.0
    reserve = 0.0
    qty = 0.0
    cost = 0.0
    fees = 0.0
    funding = 0.0
    filled = 0
    n_tr = 1
    atr_fill = 0.0
    trailing = False
    best = 0.0
    stop = 0.0
    trail_floor_px = 0.0
    ext = 0.0
    prices = np.empty(1)
    qtys = np.empty(1)

    for t in range(start, end):
        if not in_cycle:
            if equity <= 1e-9:
                equity_curve[t] = equity
                continue
            sd = sides[t]
            sc = scale[t] if sd > 0 else 1.0
            if t > last_exit and sd != 0 and sc > 0.0:
                lvl = lvl_long[t] if sd > 0 else lvl_short[t]
                if d6_armed and d6_side == sd:
                    if np.isnan(lvl) or sd * (d6_level - lvl) > 0.0:
                        lvl = d6_level
                adv = l[t] if sd > 0 else h[t]
                fill = np.nan
                if lvl == np.inf:
                    fill = o[t]
                elif not np.isnan(lvl):
                    if sd * (lvl - o[t]) >= 0.0:
                        fill = o[t]
                    elif sd * (lvl - adv) > 0.0:
                        fill = lvl
                if not np.isnan(fill):
                    # ---- ouverture du cycle : tranche 1 au marché ----------
                    s = sd
                    k = 0 if s > 0 else 1
                    n_tr = ntr2[k]
                    p1 = fill * (1.0 + s * slip_mkt)
                    C = (min(equity, stake) if stake > 0.0 else equity * frac) * sc
                    reserve = equity - C
                    prices, qtys, _liqs = build_ladder_side(p1, C, lev2[k], n_tr, mmr2[k], safety2[k], s)
                    qty = qtys[0]
                    cost = qty * p1
                    fees = cost * fee_mkt
                    funding = 0.0
                    filled = 1
                    atr_fill = atr_tp[t]
                    trailing = False
                    ext = p1
                    d6_armed = False
                    in_cycle = True
                    cy_start[ncy] = t
                    cy_side[ncy] = s
                    cy_cap[ncy] = C
                    cy_entry[ncy] = p1
                    cy_eq_before[ncy] = equity
                    # la suite de la bougie (mouvement adverse) est traitée ci-dessous
        if in_cycle:
            fills_now = cy_start[ncy] == t
            exit_px = np.nan
            exit_type = 0
            adv = l[t] if s > 0 else h[t]
            fav = h[t] if s > 0 else l[t]
            # 1. ouverture
            if not fills_now and regime_exit == 1 and sides[t] != s:
                exit_px = o[t] * (1.0 - s * slip_mkt)      # coupure / bascule : fermeture au marché
                exit_type = EXIT_REGIME
            elif not fills_now:
                if trailing:
                    stop = best - s * trail_m2[k] * atr_trail[t]
                    if s * (stop - trail_floor_px) < 0.0:
                        stop = trail_floor_px
                    if s * (o[t] - stop) <= 0.0:
                        exit_px = o[t] * (1.0 - s * slip_mkt)
                        exit_type = EXIT_TRAIL
                else:
                    tp = _tp_price(tp_mode2[k], tp_a2[k], tp_b2[k], tp_floor2[k], C, qty, cost, fees,
                                   funding, filled, atr_fill, fee_lim, s)
                    if s * (o[t] - tp) >= 0.0:
                        if trail2[k]:
                            trailing = True
                            best = o[t]
                            fl = tp_price_side(qty, cost, fees, funding, trail_floor * C, fee_lim, s)
                            trail_floor_px = tp if s * (fl - tp) > 0.0 else fl
                        else:
                            exit_px = o[t]
                            exit_type = EXIT_TP
            # 2. mouvement adverse
            if exit_type == 0:
                if trailing and not fills_now:
                    stop = best - s * trail_m2[k] * atr_trail[t]
                    if s * (stop - trail_floor_px) < 0.0:
                        stop = trail_floor_px
                    if s * (adv - stop) <= 0.0:   # stop au marché
                        exit_px = stop * (1.0 - s * slip_mkt)
                        exit_type = EXIT_TRAIL
                if exit_type == 0:
                    while True:
                        liq = liquidation_price_side(cost, C - fees - funding, qty, mmr2[k], s)
                        if filled < n_tr and s * (prices[filled] - adv) > 0.0 and s * (prices[filled] - liq) > 0.0:
                            px = prices[filled] if s * (o[t] - prices[filled]) > 0.0 else o[t]
                            q = qtys[filled]
                            qty += q
                            cost += q * px
                            fees += q * px * fee_lim
                            filled += 1
                            atr_fill = atr_tp[t]
                            fills_now = True
                            trailing = False
                            continue
                        if s * (liq - adv) >= 0.0:
                            exit_type = EXIT_RUIN
                            px0 = liq if s * (o[t] - liq) > 0.0 else o[t]
                            exit_px = px0 * (1.0 - s * slip_liq)
                        break
                    if s * (adv - ext) < 0.0:
                        ext = adv
            # 3. mouvement favorable
            if exit_type == 0 and not fills_now:
                if trailing:
                    if s * (fav - best) > 0.0:
                        best = fav
                else:
                    tp = _tp_price(tp_mode2[k], tp_a2[k], tp_b2[k], tp_floor2[k], C, qty, cost, fees,
                                   funding, filled, atr_fill, fee_lim, s)
                    if s * (fav - tp) > 0.0:
                        if trail2[k]:
                            trailing = True
                            best = fav
                            fl = tp_price_side(qty, cost, fees, funding, trail_floor * C, fee_lim, s)
                            trail_floor_px = tp if s * (fl - tp) > 0.0 else fl
                        else:
                            exit_px = tp
                            exit_type = EXIT_TP
            # fin de données
            if exit_type == 0 and t == end - 1:
                exit_px = c[t] * (1.0 - s * slip_mkt)
                exit_type = EXIT_END
            if exit_type != 0:
                if exit_type == EXIT_TP:
                    fx = fee_lim
                elif exit_type == EXIT_RUIN:
                    fx = 0.0
                else:
                    fx = fee_mkt
                exit_fee = qty * exit_px * fx
                pnl = net_pnl_side(exit_px, qty, cost, fees, funding, fx, s)
                cycle_eq = C + pnl
                if exit_type == EXIT_RUIN and (lose_all or cycle_eq < 0.0):
                    cycle_eq = 0.0
                    pnl = -C
                equity = reserve + cycle_eq
                cy_end[ncy] = t
                cy_filled[ncy] = filled
                cy_type[ncy] = exit_type
                cy_pnl[ncy] = pnl
                cy_fees[ncy] = fees + exit_fee
                cy_fund[ncy] = funding
                cy_exit[ncy] = exit_px
                cy_mae[ncy] = s * (ext / cy_entry[ncy] - 1.0)
                ncy += 1
                in_cycle = False
                last_exit = t
                in_pos[t] = True
                if exit_type == EXIT_TP or exit_type == EXIT_TRAIL:
                    if d6_k2[k] > 0.0 and not np.isnan(atr_entry[t]):
                        d6_armed = True
                        d6_side = s
                        d6_level = exit_px - s * d6_k2[k] * atr_entry[t]
                if exit_type == EXIT_RUIN and reinject:
                    equity += capital0
                    injected += capital0
                equity_curve[t] = equity
                continue
            # 4. clôture : funding horaire (s × taux > 0 : payé) ou intérêts d'emprunt, valorisation
            if borrow:
                if s > 0:
                    debt = cost + fees + funding - C
                    if debt > 0.0:
                        funding += debt * brate2[0]
                else:
                    funding += qty * c[t] * brate2[1]
            else:
                funding += s * qty * c[t] * fund[t]
            in_pos[t] = True
            equity_curve[t] = reserve + C - fees - funding + s * (qty * c[t] - cost)
        else:
            equity_curve[t] = equity

    return (equity_curve, in_pos, ncy, cy_start[:ncy], cy_end[:ncy], cy_filled[:ncy],
            cy_type[:ncy], cy_cap[:ncy], cy_pnl[:ncy], cy_fees[:ncy], cy_fund[:ncy],
            cy_entry[:ncy], cy_exit[:ncy], cy_mae[:ncy], cy_eq_before[:ncy], injected, cy_side[:ncy])
