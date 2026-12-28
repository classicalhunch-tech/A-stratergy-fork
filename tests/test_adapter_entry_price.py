"""
tests/test_adapter_entry_price.py

Paper and live orders go out after the trigger candle closes, so the
adapter must report that candle's close, not the zone midpoint.

LONG setup: zone 98-102, midpoint entry 100, stop 95, target 110.
SHORT is the mirror image around 100.
"""

import pandas as pd
import pytest

from phase_03_paper.config import Phase3Config
from phase_03_paper.events.audit import AuditLog
from phase_03_paper.signals.adapter import StrategyAdapter
from phase_03_paper.trading.paper_engine import PaperTradeEngine
from strategy.signals import SignalType, TradeSignal, _stable_cache_key
from strategy.zones import Zone, ZoneType

NOW = pd.Timestamp("2026-01-05 10:00", tz="UTC")
SIDES = [SignalType.LONG, SignalType.SHORT]


def _trigger(side, open_, high, low, close):
    long = side == SignalType.LONG
    if not long:
        open_, high, low, close = 200 - open_, 200 - low, 200 - high, 200 - close
    zone = Zone(
        zone_type=ZoneType.DEMAND if long else ZoneType.SUPPLY,
        price_top=102.0,
        price_bottom=98.0,
        origin_start=NOW - pd.Timedelta("1h"),
        origin_end=NOW - pd.Timedelta("1h"),
        formed_from_break_at=NOW - pd.Timedelta("30min"),
    )
    signal = TradeSignal(
        signal_type=side,
        entry_price=100.0,
        stop_loss=95.0 if long else 105.0,
        take_profit=110.0 if long else 90.0,
        bar_index=4,
        setup_bar_index=3,
        zone_stable_key=_stable_cache_key(zone),
    )
    adapter = StrategyAdapter()
    adapter._pending_signals = [(signal, 4)]
    events = []
    adapter._advance_pending_signals(
        current_index=6,
        current_time=NOW,
        current_open=float(open_),
        current_high=float(high),
        current_low=float(low),
        current_close=float(close),
        visible_zones=[zone],
        triggered_events=events,
    )
    assert adapter.pending_count == 0
    assert adapter.errors == []
    return events


@pytest.mark.parametrize("side", SIDES)
def test_event_reports_the_close_and_its_real_risk(side):
    # The candle taps the zone edge (101) but never reaches 100.
    (event,) = _trigger(side, 106, 107, 101, 104)
    expected = 104.0 if side == SignalType.LONG else 96.0
    assert event.fill_price == expected
    assert event.signal.entry_price == expected
    assert event.initial_risk == pytest.approx(9.0)
    assert event.signal.risk_reward_ratio == pytest.approx(6 / 9)


@pytest.mark.parametrize("side", SIDES)
def test_no_trade_when_the_candle_already_closed_past_the_target(side):
    assert _trigger(side, 101, 112, 101, 111) == []


@pytest.mark.parametrize("side", SIDES)
def test_paper_trade_opens_near_the_close(side):
    (event,) = _trigger(side, 106, 107, 101, 104)
    trade = PaperTradeEngine(Phase3Config(), AuditLog()).on_signal(
        event.signal, now=NOW.to_pydatetime()
    )
    # half of the 0.30 spread plus 0.10 slippage, always adverse
    expected = 104.25 if side == SignalType.LONG else 95.75
    assert trade.entry == pytest.approx(expected)
