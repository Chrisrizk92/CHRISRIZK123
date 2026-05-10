"""
Yahoo Finance data layer — intraday OHLCV, options chains, and IV rank.
"""
import logging
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Price / OHLCV helpers
# ---------------------------------------------------------------------------

def get_intraday(ticker: str, interval: str = "5m", days: int = 5) -> pd.DataFrame:
    """
    Return intraday OHLCV bars for *ticker*.

    interval: yfinance interval string — '1m','2m','5m','15m','30m','60m','90m'
    days: how many calendar days back to fetch (max 60 for 1m, 730 for 1h)
    """
    end   = datetime.utcnow()
    start = end - timedelta(days=days)
    df = yf.download(
        ticker,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        interval=interval,
        auto_adjust=True,
        progress=False,
    )
    if df.empty:
        logger.warning("No intraday data returned for %s", ticker)
        return df
    df.index = pd.to_datetime(df.index, utc=True)
    df.columns = [c.lower() for c in df.columns]
    return df


def get_daily(ticker: str, years: int = 1) -> pd.DataFrame:
    """Daily OHLCV bars going back *years* years — used for IV-rank calculation."""
    end   = datetime.utcnow()
    start = end - timedelta(days=365 * years)
    df = yf.download(
        ticker,
        start=start.strftime("%Y-%m-%d"),
        end=end.strftime("%Y-%m-%d"),
        interval="1d",
        auto_adjust=True,
        progress=False,
    )
    if df.empty:
        logger.warning("No daily data returned for %s", ticker)
        return df
    df.columns = [c.lower() for c in df.columns]
    return df


def get_current_price(ticker: str) -> float:
    """Fast last-price lookup via yfinance Ticker.fast_info."""
    t = yf.Ticker(ticker)
    try:
        return float(t.fast_info["last_price"])
    except Exception:
        hist = t.history(period="1d", interval="1m")
        if hist.empty:
            raise ValueError(f"Cannot fetch price for {ticker}")
        return float(hist["Close"].iloc[-1])


# ---------------------------------------------------------------------------
# Options chain helpers
# ---------------------------------------------------------------------------

def get_options_chain(
    ticker: str,
    min_dte: int = 1,
    max_dte: int = 14,
) -> dict[str, pd.DataFrame]:
    """
    Return a dict with keys 'calls' and 'puts', each a merged DataFrame of
    all expiration dates that fall within [min_dte, max_dte].
    """
    t = yf.Ticker(ticker)
    expirations = t.options  # tuple of 'YYYY-MM-DD' strings

    if not expirations:
        logger.warning("No options expirations found for %s", ticker)
        return {"calls": pd.DataFrame(), "puts": pd.DataFrame()}

    today = datetime.utcnow().date()
    all_calls, all_puts = [], []

    for exp_str in expirations:
        exp_date = datetime.strptime(exp_str, "%Y-%m-%d").date()
        dte = (exp_date - today).days
        if not (min_dte <= dte <= max_dte):
            continue
        try:
            chain = t.option_chain(exp_str)
        except Exception as e:
            logger.error("Failed fetching chain for %s %s: %s", ticker, exp_str, e)
            continue

        for df, bucket in [(chain.calls, all_calls), (chain.puts, all_puts)]:
            df = df.copy()
            df["expiration"] = exp_str
            df["dte"]        = dte
            bucket.append(df)

    calls = pd.concat(all_calls, ignore_index=True) if all_calls else pd.DataFrame()
    puts  = pd.concat(all_puts,  ignore_index=True) if all_puts  else pd.DataFrame()

    if not calls.empty:
        calls = _clean_chain(calls)
    if not puts.empty:
        puts = _clean_chain(puts)

    return {"calls": calls, "puts": puts}


def _clean_chain(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column types returned by yfinance option_chain."""
    numeric_cols = [
        "strike", "lastPrice", "bid", "ask", "change", "percentChange",
        "volume", "openInterest", "impliedVolatility",
        "delta", "gamma", "theta", "vega",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# ---------------------------------------------------------------------------
# Implied Volatility Rank (IVR)
# ---------------------------------------------------------------------------

def get_iv_rank(ticker: str) -> Optional[float]:
    """
    Approximate IVR over the past 52 weeks using daily close-to-close
    historical volatility as a proxy for IV.

    Returns a value in [0, 100] — higher = elevated vol environment.
    Returns None if insufficient data.
    """
    df = get_daily(ticker, years=1)
    if df.empty or len(df) < 30:
        return None

    log_ret = np.log(df["close"] / df["close"].shift(1)).dropna()

    # 30-day rolling HV (annualised)
    hv_30 = log_ret.rolling(30).std() * np.sqrt(252) * 100
    hv_30 = hv_30.dropna()

    if len(hv_30) < 2:
        return None

    current_hv = hv_30.iloc[-1]
    iv_52w_low  = hv_30.min()
    iv_52w_high = hv_30.max()

    if iv_52w_high == iv_52w_low:
        return 50.0

    rank = (current_hv - iv_52w_low) / (iv_52w_high - iv_52w_low) * 100
    return round(float(rank), 1)


# ---------------------------------------------------------------------------
# Convenience multi-ticker scan
# ---------------------------------------------------------------------------

def scan_universe(
    tickers: list[str],
    interval: str = "5m",
    days: int = 5,
) -> dict[str, pd.DataFrame]:
    """Fetch intraday bars for a list of tickers; skip failures silently."""
    result = {}
    for ticker in tickers:
        try:
            df = get_intraday(ticker, interval=interval, days=days)
            if not df.empty:
                result[ticker] = df
        except Exception as e:
            logger.error("Error fetching %s: %s", ticker, e)
    return result
