"""
Day trading orchestrator — ties data, strategies, options selection,
risk management, and order execution together into a single scan loop.

Usage
-----
  # Paper-trade dry run (no orders sent):
  python main.py

  # Paper-trade with real Alpaca paper orders:
  DRY_RUN=false python main.py

  # Scan once and print signals (no trading):
  python main.py --scan-only

  # Override watchlist:
  python main.py --tickers AAPL TSLA SPY

Environment variables (put in .env file)
-----------------------------------------
  ALPACA_API_KEY=<key>
  ALPACA_SECRET_KEY=<secret>
  ALPACA_PAPER=true           # false for live trading
  DRY_RUN=true                # false to send real paper/live orders
  LOG_LEVEL=INFO
"""
import argparse
import logging
import sys
import time
from datetime import datetime

import pytz

import config
from data_fetcher import get_intraday, get_current_price
from strategies import run_all_strategies
from options_analyzer import select_contract
from risk_manager import RiskManager
from trader import AlpacaOptionsTrader


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL, logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


# ---------------------------------------------------------------------------
# Market hours check (NYSE / CBOE)
# ---------------------------------------------------------------------------

_ET = pytz.timezone("America/New_York")

def is_market_open() -> bool:
    now = datetime.now(_ET)
    if now.weekday() >= 5:   # Saturday = 5, Sunday = 6
        return False
    market_open  = now.replace(hour=9,  minute=30, second=0, microsecond=0)
    market_close = now.replace(hour=16, minute=0,  second=0, microsecond=0)
    return market_open <= now <= market_close


def time_until_open() -> int:
    """Seconds until next market open (9:30 ET)."""
    now = datetime.now(_ET)
    target = now.replace(hour=9, minute=30, second=0, microsecond=0)
    if now >= target:
        # Already past 9:30 — next open is tomorrow
        from datetime import timedelta
        target += timedelta(days=1)
    return max(0, int((target - now).total_seconds()))


# ---------------------------------------------------------------------------
# Single scan pass
# ---------------------------------------------------------------------------

def scan_and_trade(
    tickers: list[str],
    trader: AlpacaOptionsTrader,
    rm: RiskManager,
    dry_run_report: list,
) -> None:
    """Scan all tickers, generate signals, and open trades where warranted."""
    for ticker in tickers:
        if rm.is_halted:
            logger.warning("Daily loss limit hit — skipping remaining tickers")
            break

        logger.info("─── Scanning %s ───────────────────────────────", ticker)

        # 1. Fetch intraday bars
        try:
            df = get_intraday(ticker, interval="5m", days=3)
        except Exception as e:
            logger.error("Data fetch failed for %s: %s", ticker, e)
            continue

        if df.empty or len(df) < 40:
            logger.info("%s — insufficient bars (%d), skipping", ticker, len(df))
            continue

        # 2. Generate composite signal
        signal = run_all_strategies(ticker, df)
        logger.info(
            "%s signal: %s (confidence=%.2f)",
            ticker,
            signal.direction or "none",
            signal.confidence,
        )
        for s in signal.signals:
            logger.debug("  [%s] %s → %s", s.strategy, s.reason, s.direction)

        if not signal.is_actionable:
            continue

        # 3. Select best contract
        try:
            current_price = get_current_price(ticker)
        except Exception as e:
            logger.error("Price fetch failed for %s: %s", ticker, e)
            continue

        contract = select_contract(ticker, signal.direction, current_price)
        if contract is None:
            logger.info("No suitable contract found for %s %s", ticker, signal.direction)
            continue

        logger.info("Contract selected: %s", contract)

        # Collect for dry-run report
        dry_run_report.append({
            "ticker":     ticker,
            "direction":  signal.direction,
            "confidence": signal.confidence,
            "contract":   str(contract),
        })

        # 4. Execute trade
        position = trader.open_trade(contract, signal.confidence)
        if position:
            logger.info(
                "Position opened: %s × %d @ $%.2f  stop=$%.2f  target=$%.2f",
                position.symbol, position.contracts,
                position.entry_price, position.stop_loss, position.profit_target,
            )


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def run(tickers: list[str], scan_only: bool = False) -> None:
    # ---- account setup ---------------------------------------------------
    rm_portfolio_value = 25_000.0   # override if Alpaca account info is available

    rm     = RiskManager(portfolio_value=rm_portfolio_value)
    trader = AlpacaOptionsTrader(risk_manager=rm)

    account = trader.get_account()
    if account:
        pv = account.get("portfolio_value", rm_portfolio_value)
        if pv and float(pv) > 0:
            rm.portfolio_value = float(pv)
            logger.info("Portfolio value: $%,.2f", rm.portfolio_value)

    logger.info(
        "Starting day trader | tickers=%s | dry_run=%s | scan_only=%s",
        tickers, config.DRY_RUN, scan_only,
    )

    SCAN_INTERVAL_SECONDS = 300   # rescan every 5 minutes

    while True:
        if not is_market_open():
            wait = time_until_open()
            logger.info("Market closed. Waiting %d minutes until open.", wait // 60)
            if scan_only:
                logger.info("--scan-only: running one pass regardless of market hours")
            else:
                time.sleep(min(wait, 300))
                continue

        dry_run_report: list = []

        try:
            scan_and_trade(tickers, trader, rm, dry_run_report)
        except KeyboardInterrupt:
            logger.info("Interrupted by user — closing all positions")
            trader.close_all_positions()
            break
        except Exception as e:
            logger.exception("Unhandled error in scan loop: %s", e)

        # ---- monitor existing positions -----------------------------------
        if rm.open_positions and not scan_only:
            logger.info("Monitoring %d open positions…", len(rm.open_positions))

            def _mid_price(sym: str) -> float:
                # Fetch current mid via yfinance fast_info as a fallback
                import yfinance as yf
                t = yf.Ticker(sym)
                hist = t.history(period="1d", interval="1m")
                if hist.empty:
                    raise ValueError(f"No price for {sym}")
                return float((hist["High"].iloc[-1] + hist["Low"].iloc[-1]) / 2)

            trader.monitor_open_positions(_mid_price)

        # ---- end-of-pass summary -----------------------------------------
        logger.info(rm.status_report())

        if dry_run_report:
            logger.info("=== SIGNALS THIS PASS ===")
            for r in dry_run_report:
                logger.info(
                    "  %s %s (conf=%.2f): %s",
                    r["ticker"], r["direction"], r["confidence"], r["contract"],
                )

        if scan_only:
            logger.info("--scan-only: exiting after one pass")
            break

        logger.info("Sleeping %d seconds until next scan…", SCAN_INTERVAL_SECONDS)
        time.sleep(SCAN_INTERVAL_SECONDS)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Options day trader")
    p.add_argument(
        "--tickers", nargs="+", default=config.WATCHLIST,
        help="Space-separated list of tickers to scan (default: config.WATCHLIST)",
    )
    p.add_argument(
        "--scan-only", action="store_true",
        help="Run one pass, print signals, and exit without placing orders",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        run(args.tickers, scan_only=args.scan_only)
    except KeyboardInterrupt:
        logger.info("Shutting down.")
        sys.exit(0)
