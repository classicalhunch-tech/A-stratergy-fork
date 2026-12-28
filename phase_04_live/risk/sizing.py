"""
phase_04_live/risk/sizing.py

Position sizing for the live loop, plus the two MT5 reads it needs
(account info and symbol specs).

Rebuilt from the code and tests that use it: the original file had been
overwritten with a copy of main.py. The default percentages and lot cap in
LiveRiskConfig are therefore new choices, not recovered values.

Rules:
    - Lots are rounded DOWN to the broker's step, never up, so a trade
      cannot risk more than configured.
    - Anything that cannot be sized safely is rejected with a reason; it
      is never adjusted into a different trade.
    - The MT5 readers raise RuntimeError when MT5 gives no answer.

dollar_risk is lots x contract_size x event.initial_risk, i.e. it is based
on the trigger candle's close. The order manager limits how far the live
entry may move from it (max_deviation_points) and how much the real risk
may outgrow it (max_risk_growth).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
from typing import Any, Optional

from phase_03_paper.signals.adapter import AdapterSignalEvent
from strategy.signals import SignalType

FIXED_LOT = "fixed_lot"
RISK_PERCENT = "risk_percent"
SIZING_MODES = (FIXED_LOT, RISK_PERCENT)


def _is_positive(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


@dataclass(frozen=True)
class AccountInfo:
    balance: float
    equity: float
    margin_free: float
    leverage: int
    currency: str


@dataclass(frozen=True)
class SymbolTradingSpecs:
    symbol: str
    contract_size: float
    volume_min: float
    volume_max: float
    volume_step: float
    point: float
    digits: int
    # Currency in which the symbol's profit/loss is expressed. None means
    # unknown, which skips the account-currency check.
    currency_profit: Optional[str] = None


@dataclass
class LiveRiskConfig:
    """
    Sizing settings, meant to be adjusted at runtime by the dashboard
    (see risk/config_file.py) without restarting the live process.

    max_risk_percent_per_trade is a ceiling for BOTH sizing modes.
    """

    sizing_mode: str = FIXED_LOT
    fixed_lot_size: float = 0.01
    risk_percent_per_trade: float = 1.0
    max_risk_percent_per_trade: float = 2.0
    reward_multiple_override: Optional[float] = None
    max_lots_per_trade: float = 1.0

    def validate(self) -> None:
        if self.sizing_mode not in SIZING_MODES:
            raise ValueError(
                f"sizing_mode must be one of {SIZING_MODES}, "
                f"got {self.sizing_mode!r}"
            )

        for name in (
            "fixed_lot_size",
            "risk_percent_per_trade",
            "max_risk_percent_per_trade",
            "max_lots_per_trade",
        ):
            value = getattr(self, name)
            if not _is_positive(value):
                raise ValueError(f"{name} must be a number > 0, got {value!r}")

        if self.max_risk_percent_per_trade > 100:
            raise ValueError("max_risk_percent_per_trade must be <= 100")

        if self.risk_percent_per_trade > self.max_risk_percent_per_trade:
            raise ValueError(
                f"risk_percent_per_trade ({self.risk_percent_per_trade}) exceeds "
                f"max_risk_percent_per_trade ({self.max_risk_percent_per_trade})"
            )

        if self.reward_multiple_override is not None and not _is_positive(
            self.reward_multiple_override
        ):
            raise ValueError(
                "reward_multiple_override must be None or a number > 0, "
                f"got {self.reward_multiple_override!r}"
            )


@dataclass(frozen=True)
class PositionSizeResult:
    """lots and dollar_risk are None when accepted is False."""

    accepted: bool
    lots: Optional[float]
    direction: SignalType
    dollar_risk: Optional[float]
    sizing_mode: str
    # Carried through for reporting; the order manager does not apply it.
    reward_multiple_override: Optional[float] = None
    reason: Optional[str] = None


def _floor_to_step(lots: float, step: float) -> float:
    # The 1e-9 step tolerance keeps 0.28999999999999998 at 0.29.
    step_count = Decimal(repr(lots / step + 1e-9)).to_integral_value(ROUND_FLOOR)
    return float(step_count * Decimal(repr(step)))


def compute_position_size(
    event: AdapterSignalEvent,
    account: AccountInfo,
    config: LiveRiskConfig,
    specs: SymbolTradingSpecs,
) -> PositionSizeResult:
    """
    Size one triggered signal.

    Raises ValueError for an invalid config; returns accepted=False when
    this particular trade cannot be sized safely.
    """
    config.validate()

    def reject(reason: str) -> PositionSizeResult:
        return PositionSizeResult(
            accepted=False,
            lots=None,
            direction=event.signal.signal_type,
            dollar_risk=None,
            sizing_mode=config.sizing_mode,
            reward_multiple_override=config.reward_multiple_override,
            reason=reason,
        )

    if not _is_positive(event.initial_risk):
        return reject(f"Invalid stop distance: {event.initial_risk!r}")

    if not _is_positive(account.equity):
        return reject(f"Invalid account equity: {account.equity!r}")

    for name in ("contract_size", "volume_min", "volume_max", "volume_step"):
        if not _is_positive(getattr(specs, name)):
            return reject(
                f"Invalid {name} for '{specs.symbol}': {getattr(specs, name)!r}"
            )

    if specs.currency_profit and specs.currency_profit != account.currency:
        return reject(
            f"'{specs.symbol}' profit is in {specs.currency_profit} but the "
            f"account is in {account.currency}; currency conversion is not "
            "supported, so the risk cannot be calculated."
        )

    risk_per_lot = event.initial_risk * specs.contract_size
    max_lots = min(config.max_lots_per_trade, specs.volume_max)

    if config.sizing_mode == FIXED_LOT:
        lots = float(config.fixed_lot_size)
        if lots > max_lots:
            return reject(f"fixed_lot_size {lots} is above the maximum of {max_lots}")
        if not math.isclose(
            _floor_to_step(lots, specs.volume_step), lots, abs_tol=1e-9
        ):
            return reject(
                f"fixed_lot_size {lots} is not a multiple of the broker's "
                f"lot step {specs.volume_step}"
            )
    else:
        risk_budget = account.equity * config.risk_percent_per_trade / 100.0
        lots = _floor_to_step(
            min(risk_budget / risk_per_lot, max_lots), specs.volume_step
        )

    if lots < specs.volume_min - 1e-9:
        return reject(
            f"{lots} lots is below the broker minimum of {specs.volume_min}"
        )

    dollar_risk = lots * risk_per_lot
    max_dollar_risk = account.equity * config.max_risk_percent_per_trade / 100.0

    if dollar_risk > max_dollar_risk + 1e-9:
        return reject(
            f"{lots} lots would risk {dollar_risk:.2f} {account.currency}, above "
            f"max_risk_percent_per_trade={config.max_risk_percent_per_trade}% "
            f"({max_dollar_risk:.2f} {account.currency})"
        )

    return PositionSizeResult(
        accepted=True,
        lots=lots,
        direction=event.signal.signal_type,
        dollar_risk=dollar_risk,
        sizing_mode=config.sizing_mode,
        reward_multiple_override=config.reward_multiple_override,
    )


# MetaTrader5 is Windows-only, so it is imported only where it is used.
# That keeps the sizing maths testable on any machine.


def get_account_info() -> AccountInfo:
    import MetaTrader5 as mt5

    info = mt5.account_info()
    if info is None:
        raise RuntimeError(f"mt5.account_info() returned None: {mt5.last_error()}")

    return AccountInfo(
        balance=float(info.balance),
        equity=float(info.equity),
        margin_free=float(info.margin_free),
        leverage=int(info.leverage),
        currency=str(info.currency),
    )


def get_symbol_trading_specs(symbol: str) -> SymbolTradingSpecs:
    import MetaTrader5 as mt5

    info = mt5.symbol_info(symbol)
    if info is None:
        raise RuntimeError(
            f"mt5.symbol_info('{symbol}') returned None: {mt5.last_error()}"
        )

    return SymbolTradingSpecs(
        symbol=symbol,
        contract_size=float(info.trade_contract_size),
        volume_min=float(info.volume_min),
        volume_max=float(info.volume_max),
        volume_step=float(info.volume_step),
        point=float(info.point),
        digits=int(info.digits),
        currency_profit=str(info.currency_profit) or None,
    )


__all__ = [
    "AccountInfo",
    "LiveRiskConfig",
    "PositionSizeResult",
    "SymbolTradingSpecs",
    "compute_position_size",
    "get_account_info",
    "get_symbol_trading_specs",
]
