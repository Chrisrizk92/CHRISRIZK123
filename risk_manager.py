"""
Risk management — position sizing, daily loss limits, and exit rules.

All monetary amounts are in USD.
"""
import logging
from dataclasses import dataclass, field
from datetime import date
from typing import Optional

import config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Position:
    ticker:      str
    symbol:      str          # OCC option symbol
    option_type: str          # 'call' | 'put'
    contracts:   int          # number of contracts (each = 100 shares)
    entry_price: float        # premium paid per share (option mid)
    entry_cost:  float        # total cash paid = entry_price * contracts * 100
    stop_loss:   float        # premium level that triggers exit
    profit_target: float      # premium level that triggers take-profit
    trade_date:  date         = field(default_factory=date.today)

    @property
    def notional(self) -> float:
        return self.entry_price * self.contracts * 100


@dataclass
class DailyStats:
    date:         date  = field(default_factory=date.today)
    realized_pnl: float = 0.0
    trades_taken: int   = 0
    halted:       bool  = False


# ---------------------------------------------------------------------------
# Risk manager
# ---------------------------------------------------------------------------

class RiskManager:
    def __init__(self, portfolio_value: float):
        self.portfolio_value = portfolio_value
        self._daily          = DailyStats()
        self._open_positions: dict[str, Position] = {}   # symbol → Position

    # ------------------------------------------------------------------
    # Daily guard
    # ------------------------------------------------------------------

    def _reset_if_new_day(self) -> None:
        if self._daily.date != date.today():
            self._daily = DailyStats()

    @property
    def daily_pnl(self) -> float:
        return self._daily.realized_pnl

    @property
    def is_halted(self) -> bool:
        self._reset_if_new_day()
        return self._daily.halted

    def record_pnl(self, pnl: float) -> None:
        self._reset_if_new_day()
        self._daily.realized_pnl += pnl
        self._daily.trades_taken  += 1
        max_loss = -self.portfolio_value * config.MAX_DAILY_LOSS_PCT
        if self._daily.realized_pnl <= max_loss:
            self._daily.halted = True
            logger.warning(
                "Daily loss limit hit (%.2f). Trading halted for today.",
                self._daily.realized_pnl,
            )

    # ------------------------------------------------------------------
    # Position sizing
    # ------------------------------------------------------------------

    def max_position_dollars(self) -> float:
        return self.portfolio_value * config.MAX_POSITION_PCT

    def size_position(
        self,
        option_mid: float,
        confidence: float = 1.0,
    ) -> int:
        """
        Return the number of contracts to buy.

        Scales the max-dollar allocation linearly with signal confidence,
        then floors to at least 1 contract if any trade is warranted.
        confidence should be in [0.5, 1.0] for actionable signals.
        """
        if option_mid <= 0:
            return 0
        max_dollars    = self.max_position_dollars() * min(confidence, 1.0)
        cost_per_contract = option_mid * 100   # 1 contract = 100 shares
        n_contracts    = int(max_dollars // cost_per_contract)
        return max(1, n_contracts)

    # ------------------------------------------------------------------
    # Entry validation
    # ------------------------------------------------------------------

    def can_open(
        self,
        option_mid: float,
        confidence: float,
        iv_rank: Optional[float],
    ) -> tuple[bool, str]:
        """Return (allowed, reason)."""
        self._reset_if_new_day()
        if self.is_halted:
            return False, "Daily loss limit reached — trading halted"
        if iv_rank is not None and iv_rank < config.MIN_IV_RANK:
            return False, f"IV rank too low ({iv_rank:.1f} < {config.MIN_IV_RANK})"
        if confidence < 0.5:
            return False, f"Signal confidence too low ({confidence:.2f})"
        if option_mid <= 0:
            return False, "Invalid option price"
        return True, "OK"

    # ------------------------------------------------------------------
    # Exit rules
    # ------------------------------------------------------------------

    def check_exit(
        self, position: Position, current_mid: float
    ) -> tuple[bool, str]:
        """Return (should_exit, reason)."""
        pnl_pct = (current_mid - position.entry_price) / (position.entry_price + 1e-9)

        if current_mid <= position.stop_loss:
            return True, f"Stop loss hit ({pnl_pct*100:.1f}%)"
        if current_mid >= position.profit_target:
            return True, f"Profit target hit (+{pnl_pct*100:.1f}%)"
        return False, ""

    # ------------------------------------------------------------------
    # Position tracking
    # ------------------------------------------------------------------

    def open_position(self, position: Position) -> None:
        self._open_positions[position.symbol] = position
        logger.info("Opened position: %s × %d @ $%.2f",
                    position.symbol, position.contracts, position.entry_price)

    def close_position(self, symbol: str, exit_price: float) -> Optional[float]:
        pos = self._open_positions.pop(symbol, None)
        if pos is None:
            logger.warning("close_position: symbol %s not found", symbol)
            return None
        pnl = (exit_price - pos.entry_price) * pos.contracts * 100
        self.record_pnl(pnl)
        logger.info("Closed %s @ $%.2f  PnL=$%.2f", symbol, exit_price, pnl)
        return pnl

    @property
    def open_positions(self) -> dict[str, Position]:
        return dict(self._open_positions)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def build_position(
        self,
        ticker: str,
        symbol: str,
        option_type: str,
        entry_price: float,
        contracts: int,
    ) -> Position:
        """Construct a Position with pre-calculated stop and target levels."""
        stop   = entry_price * (1 - config.STOP_LOSS_PCT)
        target = entry_price * (1 + config.PROFIT_TARGET_PCT)
        cost   = entry_price * contracts * 100
        return Position(
            ticker=ticker,
            symbol=symbol,
            option_type=option_type,
            contracts=contracts,
            entry_price=entry_price,
            entry_cost=cost,
            stop_loss=stop,
            profit_target=target,
        )

    def status_report(self) -> str:
        lines = [
            f"Portfolio: ${self.portfolio_value:,.2f}",
            f"Daily PnL: ${self._daily.realized_pnl:+,.2f}",
            f"Trades today: {self._daily.trades_taken}",
            f"Halted: {self._daily.halted}",
            f"Open positions: {len(self._open_positions)}",
        ]
        for sym, pos in self._open_positions.items():
            lines.append(f"  {sym}: {pos.contracts}× @ ${pos.entry_price:.2f}")
        return "\n".join(lines)
