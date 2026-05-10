"""
Alpaca brokerage integration — options order routing.

Paper trading is used by default (ALPACA_PAPER=true in .env).
Flip to live by setting ALPACA_PAPER=false and supplying live API keys.

Alpaca options docs: https://docs.alpaca.markets/reference/getalloptions
Required SDK:  alpaca-py >= 0.20.0
"""
import logging
import time
from typing import Optional

import config
from options_analyzer import OptionsContract
from risk_manager import RiskManager, Position

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy import so the module loads even without alpaca-py installed
# ---------------------------------------------------------------------------
try:
    from alpaca.trading.client import TradingClient
    from alpaca.trading.requests import (
        MarketOrderRequest,
        LimitOrderRequest,
        GetOptionContractsRequest,
    )
    from alpaca.trading.enums import (
        OrderSide,
        TimeInForce,
        OrderType,
        AssetClass,
    )
    _ALPACA_AVAILABLE = True
except ImportError:
    _ALPACA_AVAILABLE = False
    logger.warning("alpaca-py not installed — trader will operate in dry-run mode only")


# ---------------------------------------------------------------------------
# Alpaca trader
# ---------------------------------------------------------------------------

class AlpacaOptionsTrader:
    def __init__(self, risk_manager: RiskManager):
        self.rm       = risk_manager
        self._client  = None
        self._dry_run = config.DRY_RUN

        if not self._dry_run:
            self._init_client()

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    def _init_client(self) -> None:
        if not _ALPACA_AVAILABLE:
            logger.error("alpaca-py not installed. Set DRY_RUN=true or install alpaca-py.")
            self._dry_run = True
            return

        if not config.ALPACA_API_KEY or not config.ALPACA_SECRET_KEY:
            logger.error("ALPACA_API_KEY / ALPACA_SECRET_KEY not set. Switching to dry-run.")
            self._dry_run = True
            return

        self._client = TradingClient(
            api_key=config.ALPACA_API_KEY,
            secret_key=config.ALPACA_SECRET_KEY,
            paper=config.ALPACA_PAPER,
        )
        logger.info(
            "Alpaca client initialised — %s mode",
            "paper" if config.ALPACA_PAPER else "LIVE",
        )

    def get_account(self) -> Optional[dict]:
        if self._dry_run or self._client is None:
            return {"portfolio_value": self.rm.portfolio_value, "mode": "dry-run"}
        account = self._client.get_account()
        return {
            "portfolio_value": float(account.portfolio_value),
            "cash":            float(account.cash),
            "buying_power":    float(account.buying_power),
            "status":          account.status,
        }

    # ------------------------------------------------------------------
    # Order helpers
    # ------------------------------------------------------------------

    def _place_limit_order(
        self,
        symbol: str,
        qty: int,
        limit_price: float,
        side: "OrderSide",
        tif: "TimeInForce" = None,
    ) -> Optional[str]:
        """Submit a limit order; return order ID or None on failure."""
        if tif is None:
            tif = TimeInForce.DAY

        req = LimitOrderRequest(
            symbol=symbol,
            qty=qty,
            side=side,
            type=OrderType.LIMIT,
            time_in_force=tif,
            limit_price=round(limit_price, 2),
        )
        try:
            order = self._client.submit_order(req)
            logger.info("Order submitted: %s", order.id)
            return str(order.id)
        except Exception as e:
            logger.error("Order failed for %s: %s", symbol, e)
            return None

    def _wait_fill(self, order_id: str, timeout: int = 30) -> Optional[float]:
        """Poll until filled or timeout; return filled avg price."""
        for _ in range(timeout):
            order = self._client.get_order_by_id(order_id)
            if order.status.value in ("filled", "partially_filled"):
                return float(order.filled_avg_price or 0)
            if order.status.value in ("canceled", "expired", "rejected"):
                logger.warning("Order %s ended with status %s", order_id, order.status)
                return None
            time.sleep(1)
        logger.warning("Order %s not filled within %ds — cancelling", order_id, timeout)
        try:
            self._client.cancel_order_by_id(order_id)
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------
    # Public trade interface
    # ------------------------------------------------------------------

    def open_trade(
        self,
        contract: OptionsContract,
        confidence: float,
    ) -> Optional[Position]:
        """
        Size, validate, and open an options position.

        Returns a Position object if successful, or None.
        """
        allowed, reason = self.rm.can_open(contract.mid, confidence, contract.iv_rank)
        if not allowed:
            logger.info("Trade rejected for %s: %s", contract.symbol, reason)
            return None

        n_contracts = self.rm.size_position(contract.mid, confidence)
        if n_contracts == 0:
            logger.info("Position size zero — skipping %s", contract.symbol)
            return None

        total_cost = contract.mid * n_contracts * 100
        logger.info(
            "%s %s × %d @ $%.2f  (cost=$%.2f)%s",
            "DRY-RUN" if self._dry_run else "BUYING",
            contract.symbol, n_contracts, contract.mid, total_cost,
            "" if not self._dry_run else " [no order sent]",
        )

        fill_price = contract.mid   # default for dry-run / fallback

        if not self._dry_run and self._client:
            order_id = self._place_limit_order(
                symbol=contract.symbol,
                qty=n_contracts,
                limit_price=contract.ask,   # use ask for a better fill chance
                side=OrderSide.BUY,
            )
            if order_id is None:
                return None
            filled = self._wait_fill(order_id)
            if filled is None:
                return None
            fill_price = filled

        position = self.rm.build_position(
            ticker=contract.ticker,
            symbol=contract.symbol,
            option_type=contract.option_type,
            entry_price=fill_price,
            contracts=n_contracts,
        )
        self.rm.open_position(position)
        return position

    def close_trade(
        self,
        position: Position,
        current_mid: float,
    ) -> Optional[float]:
        """
        Close an open position.  Returns realised PnL or None on failure.
        """
        logger.info(
            "%s closing %s × %d",
            "DRY-RUN" if self._dry_run else "SELLING",
            position.symbol, position.contracts,
        )

        fill_price = current_mid

        if not self._dry_run and self._client:
            order_id = self._place_limit_order(
                symbol=position.symbol,
                qty=position.contracts,
                limit_price=current_mid,
                side=OrderSide.SELL,
            )
            if order_id is None:
                return None
            filled = self._wait_fill(order_id)
            if filled is None:
                return None
            fill_price = filled

        pnl = self.rm.close_position(position.symbol, fill_price)
        return pnl

    def close_all_positions(self) -> None:
        """Emergency close — sell all open positions at market (day orders)."""
        for sym, pos in list(self.rm.open_positions.items()):
            logger.warning("Force-closing position: %s", sym)
            if not self._dry_run and self._client:
                req = MarketOrderRequest(
                    symbol=sym,
                    qty=pos.contracts,
                    side=OrderSide.SELL,
                    time_in_force=TimeInForce.DAY,
                )
                try:
                    self._client.submit_order(req)
                except Exception as e:
                    logger.error("Force-close failed for %s: %s", sym, e)
            else:
                logger.info("DRY-RUN: would close %s", sym)
            self.rm.close_position(sym, pos.entry_price * 0.7)   # assume 30% loss as placeholder

    # ------------------------------------------------------------------
    # Position monitoring
    # ------------------------------------------------------------------

    def monitor_open_positions(self, price_fn) -> None:
        """
        Check each open position against exit rules.

        price_fn(symbol) → current option mid price.
        Call this on each bar update in the main loop.
        """
        for sym, pos in list(self.rm.open_positions.items()):
            try:
                current_mid = price_fn(sym)
            except Exception as e:
                logger.error("Cannot fetch price for %s: %s", sym, e)
                continue
            should_exit, reason = self.rm.check_exit(pos, current_mid)
            if should_exit:
                logger.info("Exit triggered for %s: %s", sym, reason)
                self.close_trade(pos, current_mid)
