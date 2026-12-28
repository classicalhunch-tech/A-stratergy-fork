"""
tests/test_honest_default_fills.py

The backtest must never record an entry at a price the market did not
trade at, and must never drop a filled order that was stopped out.

LONG setup used below: zone 98-102, midpoint entry 100, stop 95, target 110.
"""

import inspect

import pandas as pd
import pytest

import strategy.backtest as bt
from strategy.backtest import run_backtest
from strategy.signals import SignalType, TradeSignal
from strategy.zones import Zone, ZoneType

QUIET = (200, 201, 199, 200)


def _run(monkeypatch, bars, side=SignalType.LONG, **kwargs):
    """Replay `bars` after a signal is born on bar 4. SHORT mirrors around 100."""
    if side == SignalType.SHORT:
        bars = [(200 - o, 200 - l, 200 - h, 200 - c) for o, h, l, c in bars]
    index = pd.date_range("2026-01-05", periods=5 + len(bars), freq="5min")
    df = pd.DataFrame(
        [QUIET] * 5 + list(bars),
        columns=["open", "high", "low", "close"],
        index=index,
    ).astype(float)
    long = side == SignalType.LONG
    zone = Zone(
        zone_type=ZoneType.DEMAND if long else ZoneType.SUPPLY,
        price_top=102.0,
        price_bottom=98.0,
        origin_start=index[1],
        origin_end=index[2],
        formed_from_break_at=index[4],
    )
    signal = TradeSignal(
        signal_type=side,
        entry_price=100.0,
        stop_loss=95.0 if long else 105.0,
        take_profit=110.0 if long else 90.0,
        bar_index=4,
        setup_bar_index=3,
        setup_timestamp=index[3],
        zone_stable_key=bt._stable_cache_key(zone),
    )
    monkeypatch.setattr(bt, "find_zones", lambda *a, **k: [zone])
    monkeypatch.setattr(bt, "_current_structure_breaks", lambda b, now: [object()])
    monkeypatch.setattr(bt, "_visible_liquidity_levels", lambda *a: [object()])
    monkeypatch.setattr(
        bt,
        "generate_flip_zone_signals",
        lambda **k: [signal] if k["upto_index"] == 4 else [],
    )
    return df, run_backtest(df, **kwargs)


SIDES = [SignalType.LONG, SignalType.SHORT]


@pytest.mark.parametrize("side", SIDES)
def test_default_enters_at_next_open_not_at_unreached_midpoint(monkeypatch, side):
    # Bar 5 taps the zone edge (101) but never trades at the 100 midpoint.
    df, result = _run(
        monkeypatch,
        [(106, 107, 101, 104), (104, 105, 103, 104), (104, 111, 103, 110)],
        side,
    )
    assert not result.errors
    (trade,) = result.trades
    assert trade.entry_time == df.index[6]
    assert trade.fill_price == df["open"].iloc[6]
    assert trade.result_status == "WIN"
    assert trade.r_multiple == pytest.approx(6 / 9)


def test_main_runner_uses_the_same_default():
    import main

    default = inspect.signature(main.run_mtf_gated_backtest).parameters["fill_mode"]
    assert default.default == inspect.signature(run_backtest).parameters["fill_mode"].default


@pytest.mark.parametrize("side", SIDES)
def test_limit_order_stopped_on_its_fill_bar_is_a_loss(monkeypatch, side):
    _, result = _run(
        monkeypatch, [(106, 107, 94, 96)], side, strict_entry_fill=True
    )
    (trade,) = result.trades
    assert trade.result_status == "LOSS"
    assert trade.r_multiple == pytest.approx(-1.0)
    assert result.total_trades_triggered == 1
    assert result.total_invalidated == 0


@pytest.mark.parametrize("side", SIDES)
def test_limit_order_survives_an_earlier_tap_of_the_zone_edge(monkeypatch, side):
    df, result = _run(
        monkeypatch,
        [(106, 107, 101, 104), (104, 105, 99, 103), (103, 111, 102, 110)],
        side,
        strict_entry_fill=True,
    )
    (trade,) = result.trades
    assert trade.entry_time == df.index[6]
    assert trade.fill_price == 100.0
    assert trade.r_multiple == pytest.approx(2.0)


@pytest.mark.parametrize("side", SIDES)
def test_limit_order_gapping_through_the_stop_is_a_full_loss(monkeypatch, side):
    _, result = _run(
        monkeypatch, [(90, 92, 88, 91)], side, strict_entry_fill=True
    )
    (trade,) = result.trades
    assert trade.result_status == "LOSS"
    assert trade.r_multiple == pytest.approx(-1.0)


def test_limit_order_expires_unfilled(monkeypatch):
    _, result = _run(
        monkeypatch,
        [(106, 107, 105, 106)] * 4,
        strict_entry_fill=True,
        max_bars_to_retest=2,
    )
    assert result.trades == []
    assert result.total_expired == 1


def test_touch_mode_must_be_asked_for_explicitly(monkeypatch):
    _, result = _run(
        monkeypatch,
        [(106, 107, 101, 104), (104, 111, 103, 110)],
        fill_mode="touch",
    )
    (trade,) = result.trades
    assert trade.fill_price == 100.0  # the old optimistic behaviour
