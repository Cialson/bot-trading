"""Tests des formules : tranches, liquidation, take profit."""
import numpy as np
import pytest

from dixiemes.ladder import (absorbable_drop, account_liquidation_price, build_ladder,
                             degressive_target, liquidation_price, net_pnl_at, tp_price_for_net)


@pytest.mark.parametrize("n, expected", [(10, 0.498), (15, 0.544), (20, 0.575)])
def test_validation_absorbable_drop_x5(n, expected):
    """Test de validation obligatoire : sans MMR ni marge de sécurité."""
    assert absorbable_drop(5.0, n, 0.0, 0.0) == pytest.approx(expected, abs=0.0006)


def test_single_tranche_liquidation_is_one_over_leverage():
    # Une tranche à x5, sans MMR : liquidation à -20 %.
    _, _, liqs = build_ladder(100.0, 1000.0, 5.0, 10, 0.0, 0.0)
    assert liqs[0] == pytest.approx(80.0)


def test_liquidation_formula():
    # coût 1000, marge 200, quantité 10, MMR 0,5 %
    assert liquidation_price(1000.0, 200.0, 10.0, 0.005) == pytest.approx(800.0 / (10 * 0.995))
    assert liquidation_price(1000.0, 200.0, 0.0, 0.005) == 0.0


def test_ladder_each_tranche_above_previous_liquidation():
    prices, qtys, liqs = build_ladder(50_000.0, 10_000.0, 5.0, 15, 0.005, 0.005)
    assert np.all(np.diff(prices) < 0)                  # niveaux décroissants
    assert np.all(np.diff(liqs) < 0)                    # la liquidation recule
    assert np.allclose(prices[1:], liqs[:-1] * 1.005)   # marge de sécurité respectée
    assert np.allclose(qtys * prices, 5.0 * 10_000 / 15)  # notionnel constant par tranche


def test_ladder_matches_formula_recomputed():
    prices, qtys, liqs = build_ladder(100.0, 1000.0, 3.0, 10, 0.005, 0.0)
    for k in range(10):
        cost = (qtys[:k + 1] * prices[:k + 1]).sum()
        assert liqs[k] == pytest.approx(liquidation_price(cost, (k + 1) * 100.0, qtys[:k + 1].sum(), 0.005))


def test_mmr_and_safety_reduce_absorbable_drop():
    assert absorbable_drop(5.0, 10, 0.005, 0.005) < absorbable_drop(5.0, 10, 0.0, 0.0)


def test_account_liquidation_equals_formula_when_fully_invested():
    prices, qtys, _ = build_ladder(100.0, 1000.0, 5.0, 10, 0.005, 0.005)
    cost, qty = (prices * qtys).sum(), qtys.sum()
    assert account_liquidation_price(cost, 1000.0, 0.0, 0.0, qty, 0.005) == \
        pytest.approx(liquidation_price(cost, 1000.0, qty, 0.005))
    # frais et funding payés : la liquidation remonte
    assert account_liquidation_price(cost, 1000.0, 5.0, 10.0, qty, 0.005) > \
        liquidation_price(cost, 1000.0, qty, 0.005)


def test_tp_price_gives_exact_net_target():
    qty, cost, fees, funding = 2.0, 200.0, 0.3, 1.2
    target = 20.0
    p = tp_price_for_net(qty, cost, fees, funding, target, 0.0002)
    assert net_pnl_at(p, qty, cost, fees, funding, 0.0002) == pytest.approx(target)


def test_tp_moves_down_when_a_tranche_fills():
    prices, qtys, _ = build_ladder(100.0, 1000.0, 5.0, 10, 0.005, 0.005)
    tp1 = tp_price_for_net(qtys[0], qtys[0] * prices[0], 0.25, 0.0, 20.0, 0.0002)
    tp2 = tp_price_for_net(qtys[:2].sum(), (qtys[:2] * prices[:2]).sum(), 0.35, 0.0, 20.0, 0.0002)
    assert tp2 < tp1
    assert tp2 > (qtys[:2] * prices[:2]).sum() / qtys[:2].sum()   # au-dessus du prix moyen


def test_degressive_target():
    assert degressive_target(0.03, 0.005, 1, 0.005) == pytest.approx(0.03)
    assert degressive_target(0.03, 0.005, 3, 0.005) == pytest.approx(0.02)
    assert degressive_target(0.03, 0.005, 10, 0.005) == pytest.approx(0.005)  # plancher


# ---- versions génériques long / short ----------------------------------------
from dixiemes.ladder import (absorbable_move, build_ladder_side, liquidation_price_side, net_pnl_side, spot_margin_mmr,
                             tp_price_side)


def test_generic_long_matches_original():
    a = build_ladder(100.0, 1000.0, 5.0, 10, 0.005, 0.005)
    b = build_ladder_side(100.0, 1000.0, 5.0, 10, 0.005, 0.005, 1)
    for x, y in zip(a, b):
        assert np.allclose(x, y)
    assert absorbable_move(5.0, 10, 0.0, 0.0, 1) == pytest.approx(absorbable_drop(5.0, 10, 0.0, 0.0))


def test_short_single_tranche_liquidates_at_plus_one_over_leverage():
    _, _, liqs = build_ladder_side(100.0, 1000.0, 5.0, 10, 0.0, 0.0, -1)
    assert liqs[0] == pytest.approx(120.0)        # +20 % à x5 sans MMR


def test_short_ladder_is_placed_above_and_pushes_liquidation_up():
    prices, qtys, liqs = build_ladder_side(100.0, 1000.0, 5.0, 10, 0.005, 0.005, -1)
    assert np.all(np.diff(prices) > 0) and np.all(np.diff(liqs) > 0)
    assert np.allclose(prices[1:], liqs[:-1] * (1 - 0.005))      # juste sous la liquidation
    assert absorbable_move(5.0, 10, 0.005, 0.005, -1) == pytest.approx(0.632, abs=0.001)


def test_short_liquidation_formula_matches_equity_condition():
    # équité = marge + produit − qté × P = MMR × qté × P au prix de liquidation
    cost, margin, qty, mmr = 1000.0, 200.0, 10.0, 0.005
    p = liquidation_price_side(cost, margin, qty, mmr, -1)
    assert margin + cost - qty * p == pytest.approx(mmr * qty * p)


def test_short_tp_gives_exact_net_target_and_is_below_average():
    qty, cost, fees, funding = 2.0, 200.0, 0.3, -1.2       # funding négatif = reçu
    p = tp_price_side(qty, cost, fees, funding, 20.0, 0.0002, -1)
    assert net_pnl_side(p, qty, cost, fees, funding, 0.0002, -1) == pytest.approx(20.0)
    assert p < cost / qty


def test_spot_margin_liquidation_matches_account_mm_rate():
    """Au prix de liquidation, taux MM du compte = mmr × dette / (cr × valeur SOL − dette) = seuil."""
    bmmr, cr, th = 0.05, 0.95, 0.8
    ml, ms = spot_margin_mmr(bmmr, cr, th)
    C, cost, fees, qty = 1000.0, 3000.0, 7.5, 30.0
    p = liquidation_price_side(cost, C - fees, qty, ml, 1)
    debt = cost + fees - C
    assert bmmr * debt / (cr * qty * p - debt) == pytest.approx(th)
    # short : dette SOL, collatéral USDC = C + produit − frais
    p = liquidation_price_side(cost, C - fees, qty, ms, -1)
    assert bmmr * qty * p / (C + cost - fees - qty * p) == pytest.approx(th)
