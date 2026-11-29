"""Tests du moteur sur des bougies synthétiques."""
import numpy as np
import pandas as pd
import pytest

from dixiemes.engine import EXIT_END, EXIT_REGIME, EXIT_RUIN, EXIT_TP, EXIT_TRAIL, TP_DEGRESSIVE, TP_FIXED, simulate
from dixiemes.ladder import build_ladder, tp_price_for_net
from dixiemes import indicators as ind

CAP = 10_000.0


def sim(bars, levels=None, lev=5.0, n=10, mmr=0.005, safety=0.005, fee_lim=0.0002, fee_mkt=0.0005,
        slip=0.0, slip_liq=0.0, fund=0.0, tp_mode=TP_FIXED, tp_a=0.02, tp_b=0.0, tp_floor=0.005,
        trail=False, m=1.0, atr=1.0, reinject=False, d6=0.0, active=None, regime_exit=1,
        sides=None, short_levels=None, stake=0.0, cap=CAP, scale=None, borrow=False, brate=0.0):
    b = np.asarray(bars, float)
    o, h, l, c = b[:, 0].copy(), b[:, 1].copy(), b[:, 2].copy(), b[:, 3].copy()
    nb = len(c)
    if sides is None:
        sides = np.ones(nb, dtype=np.int64) if active is None else np.asarray(active, dtype=np.int64)
    if levels is None:
        levels = np.full(nb, np.nan)
        levels[0] = np.inf                       # entrée à l'ouverture de la 1re bougie
    if short_levels is None:
        short_levels = np.asarray(levels, float)
    a = np.full(nb, atr)
    two = lambda v, dt=np.float64: np.array([v, v], dtype=dt)
    out = simulate(o, h, l, c, np.full(nb, fund), np.asarray(levels, float), np.asarray(short_levels, float),
                   a, a, a, 0, nb, cap, 1.0, stake, reinject, np.asarray(sides, dtype=np.int64), regime_exit,
                   np.ones(nb) if scale is None else np.asarray(scale, float),
                   two(lev), two(n, np.int64), two(safety), two(tp_mode, np.int64), two(tp_a), two(tp_b),
                   two(tp_floor), two(trail, np.bool_), two(m), two(d6),
                   two(mmr), fee_lim, fee_mkt, slip, slip_liq, True, 0.005, borrow, two(brate))
    keys = ["eq", "inpos", "ncy", "start", "end", "filled", "type", "cap", "pnl", "fees", "fund",
            "entry", "exit", "mae", "eqb", "injected", "side"]
    return dict(zip(keys, out))


def test_tp_hit_gives_exact_net_target():
    bars = [(100, 100.5, 99.8, 100.2), (100.2, 100.6, 100, 100.4), (100.4, 110, 100.3, 109)]
    r = sim(bars)
    assert r["ncy"] == 1 and r["type"][0] == EXIT_TP and r["end"][0] == 2
    assert r["pnl"][0] == pytest.approx(0.02 * CAP)
    assert r["eq"][2] == pytest.approx(CAP * 1.02)


def test_tp_net_of_funding():
    bars = [(100, 100.5, 99.8, 100.2)] * 5 + [(100.2, 110, 100, 109)]
    r = sim(bars, fund=0.0005)
    assert r["fund"][0] > 0
    assert r["pnl"][0] == pytest.approx(0.02 * CAP)   # le TP est recalculé avec le funding payé


def test_no_tp_in_bar_where_tranche_fills():
    prices, _, _ = build_ladder(100.0, CAP, 5.0, 10, 0.005, 0.005)
    p2 = prices[1]
    bars = [(100, 100.2, 99.9, 100), (100, 120, p2 - 0.5, 110), (110, 111, 109, 110)]
    r = sim(bars)
    assert r["filled"][0] == 2
    assert r["end"][0] == 2              # pas de sortie dans la bougie 1 malgré le haut à 120


def test_limit_requires_strict_crossing():
    prices, _, _ = build_ladder(100.0, CAP, 5.0, 10, 0.005, 0.005)
    p2 = prices[1]
    bars = [(100, 100.2, 99.9, 100), (100, 100, p2, p2 + 1), (p2 + 1, p2 + 1, p2 + 0.5, p2 + 1)]
    r = sim(bars)
    assert r["filled"][0] == 1          # bas = niveau exact : pas de remplissage


def test_ruin_after_all_tranches_and_worst_case_ordering():
    prices, _, liqs = build_ladder(100.0, CAP, 5.0, 10, 0.005, 0.005)
    low = liqs[-1] * 0.99
    # une seule bougie énorme : touche toutes les tranches, la liquidation ET un haut très élevé
    bars = [(100, 100.1, 99.9, 100), (100, 500, low, 300)]
    r = sim(bars)
    assert r["type"][0] == EXIT_RUIN
    assert r["filled"][0] == 10
    assert r["eq"][1] == 0.0
    assert r["mae"][0] == pytest.approx(low / 100 - 1)


def test_no_ruin_just_above_final_liquidation():
    prices, _, liqs = build_ladder(100.0, CAP, 5.0, 10, 0.0, 0.0)
    bars = [(100, 100.1, 99.9, 100)] + [(100, 100, liqs[-1] * 1.002, liqs[-1] * 1.01)]
    r = sim(bars, mmr=0.0, safety=0.0, fee_lim=0.0, fee_mkt=0.0)
    assert r["type"][0] == EXIT_END and r["filled"][0] == 10


def test_stop_mode_halts_and_reinject_continues():
    _, _, liqs = build_ladder(100.0, CAP, 5.0, 10, 0.005, 0.005)
    crash = (100, 100, liqs[-1] * 0.9, liqs[-1] * 0.95)
    lv = np.full(4, np.inf)
    bars = [(100, 100.1, 99.9, 100), crash, (100, 101, 99, 100), (100, 101, 99, 100)]
    r = sim(bars, levels=lv)
    assert r["ncy"] == 1 and np.all(r["eq"][1:] == 0)
    r2 = sim(bars, levels=lv, reinject=True)
    assert r2["ncy"] >= 2 and r2["injected"] == 2 * CAP


def test_fixed_stake_engages_only_stake_and_ruin_keeps_surplus():
    bars = [(100, 100.5, 99.8, 100.2), (100.2, 100.6, 100, 100.4), (100.4, 110, 100.3, 109)]
    r = sim(bars, stake=CAP, cap=3 * CAP)
    assert r["cap"][0] == pytest.approx(CAP)
    assert r["eq"][2] == pytest.approx(3 * CAP + 0.02 * CAP)
    _, _, liqs = build_ladder(100.0, CAP, 5.0, 10, 0.005, 0.005)
    crash = (100, 100, liqs[-1] * 0.9, liqs[-1] * 0.95)
    lv = np.full(4, np.inf)
    bars = [(100, 100.1, 99.9, 100), crash, (100, 101, 99, 100), (100, 101, 99, 100)]
    r = sim(bars, levels=lv, stake=CAP, cap=3 * CAP)
    assert r["type"][0] == EXIT_RUIN and r["eq"][1] == pytest.approx(2 * CAP)   # le surplus n'est pas touché
    assert r["ncy"] >= 2 and r["cap"][1] == pytest.approx(CAP)                  # la mise est reconstituée


def test_anti_top_scale_blocks_or_shrinks_entries():
    bars = [(100, 100.5, 99.8, 100.2), (100.2, 100.6, 100, 100.4), (100.4, 110, 100.3, 109)]
    lv = np.full(3, np.inf)
    r = sim(bars, levels=lv, scale=[0.0, 1.0, 1.0])
    assert r["start"][0] == 1                         # bougie 0 bloquée
    r = sim(bars, levels=lv, scale=[0.5, 1.0, 1.0])
    assert r["cap"][0] == pytest.approx(CAP / 2)
    assert r["eq"][2] == pytest.approx(CAP + 0.02 * CAP / 2)


def test_entry_trigger_level_inside_bar():
    lv = np.array([np.nan, 98.0, np.nan])
    bars = [(100, 100, 99, 100), (100, 100.5, 97, 99), (99, 99.5, 98.5, 99)]
    r = sim(bars, levels=lv, slip=0.0005)
    assert r["start"][0] == 1
    assert r["entry"][0] == pytest.approx(98.0 * 1.0005)


def test_trailing_tp_activates_then_exits_on_stop():
    # TP net 2 % avec une tranche x5 ~ 104,07 : activation du suiveur en bougie 1
    bars = [(100, 100.2, 99.9, 100), (100, 105, 99.9, 104.8), (104.8, 106, 105.2, 105.8),
            (105.5, 105.6, 104.0, 104.5)]
    r = sim(bars, trail=True, m=1.0, atr=1.0, slip=0.0)
    assert r["type"][0] == EXIT_TRAIL
    assert r["end"][0] == 3
    # stop = plus haut (106) - 1 ATR = 105, ordre stop au marché
    assert r["exit"][0] == pytest.approx(105.0)
    assert r["pnl"][0] > 0.02 * CAP


def test_degressive_tp_uses_lower_target_with_more_tranches():
    prices, _, _ = build_ladder(100.0, CAP, 5.0, 10, 0.005, 0.005)
    bars = [(100, 100.2, 99.9, 100), (100, 100, prices[2] - 0.1, prices[2]),
            (prices[2], 130, prices[2], 125)]
    r = sim(bars, tp_mode=TP_DEGRESSIVE, tp_a=0.03, tp_b=0.005, tp_floor=0.005)
    assert r["filled"][0] == 3
    assert r["pnl"][0] == pytest.approx(0.02 * CAP)


def test_d6_reentry_after_tp():
    lv = np.full(6, np.nan)
    lv[0] = np.inf
    bars = [(100, 100.2, 99.9, 100), (100, 110, 99.9, 109), (109, 109.5, 102.5, 107),
            (107, 107.5, 106.5, 107), (107, 107, 106.9, 107), (107, 107, 106.9, 107)]
    r = sim(bars, levels=lv, d6=1.0, atr=1.0)
    assert r["ncy"] >= 2
    assert r["start"][1] == 2      # réentrée sur baisse d'1 ATR sous le prix de sortie


def test_indicators_have_no_lookahead():
    idx = pd.date_range("2024-01-01", periods=600, freq="1h", tz="UTC")
    rng = np.random.default_rng(0)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 600)))
    df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1.0}, index=idx)
    a = ind.align(ind.atr(df), "1h", idx)
    df2 = df.copy()
    df2.iloc[400:, :4] *= 3.0                          # on modifie le futur
    b = ind.align(ind.atr(df2), "1h", idx)
    assert np.allclose(a[:401], b[:401], equal_nan=True)   # bougie 400 ne voit que 0..399
    assert not np.allclose(a[401:], b[401:])
    # la valeur alignée à t est celle de la bougie t-1
    assert a[100] == pytest.approx(ind.atr(df).iloc[99])


def test_inactive_bars_block_entries():
    lv = np.full(4, np.inf)
    bars = [(100, 100.2, 99.9, 100)] * 4
    r = sim(bars, levels=lv, active=np.array([False, False, True, True]))
    assert r["ncy"] == 1 and r["start"][0] == 2


def test_regime_switch_closes_position_at_market():
    prices, _, _ = build_ladder(100.0, CAP, 5.0, 10, 0.005, 0.005)
    bars = [(100, 100.2, 99.9, 100), (100, 100, prices[1] - 0.5, prices[1]), (85, 86, 84, 85), (85, 86, 84, 85)]
    act = np.array([True, True, False, False])
    r = sim(bars, active=act, slip=0.0005)
    assert r["type"][0] == EXIT_REGIME and r["end"][0] == 2
    assert r["exit"][0] == pytest.approx(85 * (1 - 0.0005))
    assert r["pnl"][0] < 0
    r2 = sim(bars, active=act, regime_exit=0)       # « finish » : le cycle reste ouvert
    assert r2["type"][0] == EXIT_END and r2["filled"][0] == 2


# ---- short miroir -------------------------------------------------------------
from dixiemes.ladder import build_ladder_side, tp_price_side


def _short(nb):
    return np.full(nb, -1, dtype=np.int64)


def test_short_tp_gives_exact_net_target():
    bars = [(100, 100.1, 99.8, 99.9), (99.9, 100, 99.5, 99.6), (99.6, 99.7, 90, 91)]
    r = sim(bars, sides=_short(3))
    assert r["side"][0] == -1 and r["type"][0] == EXIT_TP
    assert r["pnl"][0] == pytest.approx(0.02 * CAP)


def test_short_funding_positive_is_received():
    bars = [(100, 100.1, 99.8, 100)] * 5
    r = sim(bars, sides=_short(5), fund=0.0005)
    assert r["fund"][0] < 0                      # funding positif : le short reçoit
    rl = sim(bars, fund=0.0005)
    assert rl["fund"][0] > 0


def test_short_fills_tranches_on_rises_and_no_tp_same_bar():
    prices, _, _ = build_ladder_side(100.0, CAP, 5.0, 10, 0.005, 0.005, -1)
    p2 = prices[1]
    bars = [(100, 100.2, 99.9, 100), (100, p2 + 0.5, 50, 60), (60, 61, 59, 60)]
    r = sim(bars, sides=_short(3))
    assert r["filled"][0] == 2
    assert r["end"][0] == 2                    # haut avant bas : pas de TP dans la bougie de remplissage


def test_short_ruin_when_rise_exceeds_absorbable():
    _, _, liqs = build_ladder_side(100.0, CAP, 5.0, 10, 0.005, 0.005, -1)
    bars = [(100, 100.1, 99.9, 100), (100, liqs[-1] * 1.01, 10, 50)]
    r = sim(bars, sides=_short(2))
    assert r["type"][0] == EXIT_RUIN and r["filled"][0] == 10 and r["eq"][1] == 0.0


def test_switch_long_to_short_closes_and_reopens():
    bars = [(100, 100.2, 99.9, 100)] * 2 + [(100, 100.3, 99.9, 100)] * 3
    sides = np.array([1, 1, -1, -1, -1], dtype=np.int64)
    lv = np.full(5, np.inf)
    r = sim(bars, levels=lv, short_levels=lv, sides=sides)
    assert r["side"][0] == 1 and r["type"][0] == EXIT_REGIME and r["end"][0] == 2
    assert r["ncy"] >= 2 and r["side"][1] == -1 and r["start"][1] == 3


def test_spot_margin_interest_only_on_borrowed_amount():
    """Spot sur marge : pas d'intérêts tant que C n'est pas dépensé, puis taux × dette."""
    flat = [(100, 100.5, 99.5, 100)] * 5
    r = sim(flat, lev=4.0, n=10, fee_lim=0.0, fee_mkt=0.0, borrow=True, brate=0.001)
    assert r["type"][0] == EXIT_END and r["filled"][0] == 1 and r["fund"][0] == 0.0
    # chute qui remplit les tranches 2 et 3 : notionnel 1,2 C > C -> dette
    ladder = build_ladder(100.0, CAP, 4.0, 10, 0.005, 0.005)[0]
    low = (ladder[2] - 0.01)
    bars = [(100, 100.5, 99.5, 100), (100, 100, low, low + 0.5)] + [(low + 0.5, low + 1, low, low + 0.5)] * 2
    r = sim(bars, lev=4.0, n=10, fee_lim=0.0, fee_mkt=0.0, borrow=True, brate=0.001)
    assert r["filled"][0] == 3
    debt = 3 * 0.4 * CAP - CAP
    # intérêts à la clôture des bougies 2 et 3 (la dernière bougie ferme le cycle), dette capitalisée
    assert r["fund"][0] == pytest.approx(debt * 0.001 + debt * 1.001 * 0.001)
