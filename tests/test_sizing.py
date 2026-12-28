"""Tests for phase_04_live/risk/sizing.py (no MT5 terminal needed)."""

import json
import sys
from types import SimpleNamespace

import pytest

from phase_03_paper.signals.adapter import AdapterSignalEvent
from phase_04_live.risk.config_file import apply_config_file
from phase_04_live.risk.sizing import (
    AccountInfo,
    LiveRiskConfig,
    SymbolTradingSpecs,
    compute_position_size,
    get_account_info,
    get_symbol_trading_specs,
)
from strategy.signals import SignalType


def event(risk=3.0, direction=SignalType.LONG):
    return AdapterSignalEvent(
        signal=SimpleNamespace(signal_type=direction),
        setup_bar_index=1,
        trigger_bar_index=2,
        fill_price=4000.0,
        initial_risk=risk,
    )


def account(equity=10_000.0, currency="USD"):
    return AccountInfo(
        balance=10_000.0,
        equity=equity,
        margin_free=equity,
        leverage=100,
        currency=currency,
    )


def gold(**overrides):
    values = dict(
        symbol="XAUUSD",
        contract_size=100.0,
        volume_min=0.01,
        volume_max=100.0,
        volume_step=0.01,
        point=0.01,
        digits=2,
        currency_profit="USD",
    )
    values.update(overrides)
    return SymbolTradingSpecs(**values)


def percent(**overrides):
    return LiveRiskConfig(sizing_mode="risk_percent", **overrides)


def test_default_is_the_smallest_fixed_lot():
    result = compute_position_size(event(), account(), LiveRiskConfig(), gold())
    assert result.accepted
    assert result.lots == 0.01
    assert result.direction == SignalType.LONG
    assert result.dollar_risk == pytest.approx(3.0)  # $3 x 100 oz x 0.01


def test_risk_percent_rounds_down_so_risk_is_never_exceeded():
    # 1% of 10,000 = $100; $300 risk per lot -> 0.333 -> 0.33 lots
    result = compute_position_size(event(), account(), percent(), gold())
    assert result.lots == 0.33
    assert result.dollar_risk == pytest.approx(99.0)


def test_exact_lot_steps_are_not_lost_to_float_error():
    # $87 / $300 per lot = 0.29 exactly (0.28999... in floats)
    config = percent(risk_percent_per_trade=0.87)
    assert compute_position_size(event(), account(), config, gold()).lots == 0.29


def test_risk_percent_uses_equity_not_balance():
    result = compute_position_size(event(), account(equity=5_000.0), percent(), gold())
    assert result.lots == 0.16


def test_never_rounds_up_to_the_broker_minimum():
    result = compute_position_size(event(), account(equity=100.0), percent(), gold())
    assert not result.accepted
    assert result.lots is None and result.dollar_risk is None
    assert "minimum" in result.reason


def test_fixed_lot_is_refused_when_it_risks_more_than_the_ceiling():
    # 0.01 lot risks $3, which is 3% of a $100 account.
    result = compute_position_size(
        event(), account(equity=100.0), LiveRiskConfig(), gold()
    )
    assert not result.accepted
    assert "max_risk_percent_per_trade" in result.reason


def test_lot_caps_apply_to_percent_sizing():
    config = percent(max_lots_per_trade=0.2)
    assert compute_position_size(event(), account(), config, gold()).lots == 0.2
    specs = gold(volume_max=0.1)
    assert compute_position_size(event(), account(), percent(), specs).lots == 0.1


@pytest.mark.parametrize("lots", [0.005, 0.015, 5.0])
def test_invalid_fixed_lots_are_rejected_not_adjusted(lots):
    config = LiveRiskConfig(fixed_lot_size=lots, max_lots_per_trade=1.0)
    assert not compute_position_size(event(), account(), config, gold()).accepted


@pytest.mark.parametrize("risk", [0.0, -1.0, float("nan"), float("inf")])
def test_bad_stop_distance_is_rejected(risk):
    assert not compute_position_size(
        event(risk), account(), LiveRiskConfig(), gold()
    ).accepted


def test_account_currency_mismatch_is_rejected():
    # e.g. a cent account: dollar risk would be wrong by a factor of 100
    result = compute_position_size(
        event(), account(currency="USC"), LiveRiskConfig(), gold()
    )
    assert not result.accepted
    assert "USC" in result.reason


@pytest.mark.parametrize(
    "bad",
    [
        {"sizing_mode": "yolo"},
        {"fixed_lot_size": 0},
        {"fixed_lot_size": "0.01"},
        {"fixed_lot_size": float("nan")},
        {"fixed_lot_size": True},
        {"risk_percent_per_trade": -1},
        {"risk_percent_per_trade": 5.0},
        {"max_risk_percent_per_trade": 101},
        {"reward_multiple_override": 0},
        {"max_lots_per_trade": None},
    ],
)
def test_invalid_config_raises_value_error(bad):
    with pytest.raises(ValueError):
        LiveRiskConfig(**bad).validate()
    with pytest.raises(ValueError):
        compute_position_size(event(), account(), LiveRiskConfig(**bad), gold())


def test_dashboard_file_updates_config(tmp_path):
    path = tmp_path / "risk.json"
    config = LiveRiskConfig()
    path.write_text(json.dumps({"sizing_mode": "risk_percent", "fixed_lot_size": 0.02}))
    assert apply_config_file(config, path) is None
    assert config.sizing_mode == "risk_percent"
    path.write_text(json.dumps({"fixed_lot_size": "oops"}))
    assert "invalid" in apply_config_file(config, path)


def _fake_mt5(monkeypatch, account_info=None, symbol_info=None):
    monkeypatch.setitem(
        sys.modules,
        "MetaTrader5",
        SimpleNamespace(
            account_info=lambda: account_info,
            symbol_info=lambda symbol: symbol_info,
            last_error=lambda: (-1, "no connection"),
        ),
    )


def test_mt5_readers_raise_when_mt5_has_no_answer(monkeypatch):
    _fake_mt5(monkeypatch)
    with pytest.raises(RuntimeError):
        get_account_info()
    with pytest.raises(RuntimeError):
        get_symbol_trading_specs("XAUUSD")


def test_mt5_readers_map_fields(monkeypatch):
    _fake_mt5(
        monkeypatch,
        SimpleNamespace(
            balance=1.0, equity=2.0, margin_free=3.0, leverage=50, currency="USD"
        ),
        SimpleNamespace(
            trade_contract_size=100.0,
            volume_min=0.01,
            volume_max=50.0,
            volume_step=0.01,
            point=0.01,
            digits=2,
            currency_profit="USD",
        ),
    )
    assert get_account_info().equity == 2.0
    assert get_symbol_trading_specs("XAUUSD") == gold(volume_max=50.0)
