"""
Day-trading signal generation — RSI, MACD, and Bollinger Bands.

Each strategy function accepts an OHLCV DataFrame and returns a SignalResult
with a direction ('call', 'put', or None) and a confidence score (0–1).
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
import ta

import config


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SignalResult:
    ticker:     str
    direction:  Optional[str]   # 'call' | 'put' | None
    strategy:   str
    confidence: float           # 0.0 – 1.0
    reason:     str

    @property
    def is_actionable(self) -> bool:
        return self.direction is not None and self.confidence >= 0.5


@dataclass
class CompositeSignal:
    ticker:     str
    direction:  Optional[str]
    confidence: float
    signals:    list[SignalResult]

    @property
    def is_actionable(self) -> bool:
        return self.direction is not None and self.confidence >= 0.5


# ---------------------------------------------------------------------------
# Individual strategy implementations
# ---------------------------------------------------------------------------

def rsi_strategy(ticker: str, df: pd.DataFrame) -> SignalResult:
    """
    RSI momentum reversal:
      - RSI crosses up through oversold  → call signal
      - RSI crosses down through overbought → put signal
    Confidence scales linearly with how extreme RSI is beyond the threshold.
    """
    if len(df) < config.RSI_PERIOD + 5:
        return SignalResult(ticker, None, "RSI", 0.0, "Insufficient data")

    close = df["close"] if "close" in df.columns else df["Close"]
    rsi   = ta.momentum.RSIIndicator(close, window=config.RSI_PERIOD).rsi()

    current  = rsi.iloc[-1]
    previous = rsi.iloc[-2]

    if pd.isna(current) or pd.isna(previous):
        return SignalResult(ticker, None, "RSI", 0.0, "RSI NaN")

    if previous <= config.RSI_OVERSOLD < current:
        depth      = config.RSI_OVERSOLD - rsi.iloc[-3:].min()
        confidence = min(1.0, 0.5 + depth / 40)
        return SignalResult(ticker, "call", "RSI", round(confidence, 2),
                            f"RSI crossed up from oversold ({previous:.1f}→{current:.1f})")

    if previous >= config.RSI_OVERBOUGHT > current:
        height     = rsi.iloc[-3:].max() - config.RSI_OVERBOUGHT
        confidence = min(1.0, 0.5 + height / 40)
        return SignalResult(ticker, "put", "RSI", round(confidence, 2),
                            f"RSI crossed down from overbought ({previous:.1f}→{current:.1f})")

    return SignalResult(ticker, None, "RSI", 0.0,
                        f"RSI neutral at {current:.1f}")


def macd_strategy(ticker: str, df: pd.DataFrame) -> SignalResult:
    """
    MACD signal-line crossover:
      - MACD crosses above signal → call
      - MACD crosses below signal → put
    Confidence scales with the size of the histogram bar.
    """
    min_bars = config.MACD_SLOW + config.MACD_SIGNAL + 5
    if len(df) < min_bars:
        return SignalResult(ticker, None, "MACD", 0.0, "Insufficient data")

    close = df["close"] if "close" in df.columns else df["Close"]
    macd_ind = ta.trend.MACD(
        close,
        window_fast=config.MACD_FAST,
        window_slow=config.MACD_SLOW,
        window_sign=config.MACD_SIGNAL,
    )
    macd   = macd_ind.macd()
    signal = macd_ind.macd_signal()
    hist   = macd_ind.macd_diff()

    cur_hist  = hist.iloc[-1]
    prev_hist = hist.iloc[-2]

    if pd.isna(cur_hist) or pd.isna(prev_hist):
        return SignalResult(ticker, None, "MACD", 0.0, "MACD NaN")

    hist_range = hist.abs().rolling(20).max().iloc[-1]
    if hist_range == 0:
        return SignalResult(ticker, None, "MACD", 0.0, "Zero histogram range")

    if prev_hist < 0 < cur_hist:
        confidence = min(1.0, 0.5 + abs(cur_hist) / hist_range * 0.5)
        return SignalResult(ticker, "call", "MACD", round(confidence, 2),
                            f"MACD bullish crossover (hist={cur_hist:.4f})")

    if prev_hist > 0 > cur_hist:
        confidence = min(1.0, 0.5 + abs(cur_hist) / hist_range * 0.5)
        return SignalResult(ticker, "put", "MACD", round(confidence, 2),
                            f"MACD bearish crossover (hist={cur_hist:.4f})")

    return SignalResult(ticker, None, "MACD", 0.0,
                        f"MACD no crossover (hist={cur_hist:.4f})")


def bollinger_strategy(ticker: str, df: pd.DataFrame) -> SignalResult:
    """
    Bollinger Band mean-reversion + breakout:
      - Price touches lower band and closes back inside → call (mean reversion)
      - Price touches upper band and closes back inside → put (mean reversion)
      - Band squeeze followed by breakout → directional play
    """
    if len(df) < config.BB_PERIOD + 5:
        return SignalResult(ticker, None, "BB", 0.0, "Insufficient data")

    close = df["close"] if "close" in df.columns else df["Close"]
    high  = df["high"]  if "high"  in df.columns else df["High"]
    low   = df["low"]   if "low"   in df.columns else df["Low"]

    bb = ta.volatility.BollingerBands(
        close, window=config.BB_PERIOD, window_dev=config.BB_STD
    )
    upper   = bb.bollinger_hband()
    lower   = bb.bollinger_lband()
    mid     = bb.bollinger_mavg()
    pct_b   = bb.bollinger_pband()   # 0 = at lower band, 1 = at upper band
    bw      = bb.bollinger_wband()   # bandwidth (normalised)

    cur_close = close.iloc[-1]
    prev_low  = low.iloc[-2]
    prev_high = high.iloc[-2]
    prev_lower = lower.iloc[-2]
    prev_upper = upper.iloc[-2]

    # Mean-reversion: bounced off lower band
    if prev_low <= prev_lower and cur_close > lower.iloc[-1]:
        dist = (lower.iloc[-1] - cur_close) / (upper.iloc[-1] - lower.iloc[-1] + 1e-9)
        confidence = min(1.0, 0.55 + abs(dist) * 0.3)
        return SignalResult(ticker, "call", "BB", round(confidence, 2),
                            "Price bounced off lower Bollinger Band")

    # Mean-reversion: rejected at upper band
    if prev_high >= prev_upper and cur_close < upper.iloc[-1]:
        dist = (cur_close - upper.iloc[-1]) / (upper.iloc[-1] - lower.iloc[-1] + 1e-9)
        confidence = min(1.0, 0.55 + abs(dist) * 0.3)
        return SignalResult(ticker, "put", "BB", round(confidence, 2),
                            "Price rejected at upper Bollinger Band")

    # Squeeze breakout: bandwidth in bottom 20th percentile of recent range
    bw_20_pct = bw.rolling(50).quantile(0.20).iloc[-1]
    if bw.iloc[-1] <= bw_20_pct:
        if cur_close > mid.iloc[-1]:
            return SignalResult(ticker, "call", "BB", 0.55,
                                "Bollinger squeeze breakout to upside")
        else:
            return SignalResult(ticker, "put", "BB", 0.55,
                                "Bollinger squeeze breakout to downside")

    return SignalResult(ticker, None, "BB", 0.0,
                        f"%B={pct_b.iloc[-1]:.2f}, BW={bw.iloc[-1]:.4f}")


def vwap_strategy(ticker: str, df: pd.DataFrame) -> SignalResult:
    """
    VWAP reclaim / rejection:
      - Price was below VWAP and closes above → call
      - Price was above VWAP and closes below → put
    Works best on intraday (5m/15m) bars where VWAP resets each session.
    """
    if len(df) < 20:
        return SignalResult(ticker, None, "VWAP", 0.0, "Insufficient data")

    close  = df["close"]  if "close"  in df.columns else df["Close"]
    high   = df["high"]   if "high"   in df.columns else df["High"]
    low    = df["low"]    if "low"    in df.columns else df["Low"]
    volume = df["volume"] if "volume" in df.columns else df["Volume"]

    tp     = (high + low + close) / 3
    vwap   = (tp * volume).cumsum() / volume.cumsum()

    cur_close  = close.iloc[-1]
    prev_close = close.iloc[-2]
    cur_vwap   = vwap.iloc[-1]
    prev_vwap  = vwap.iloc[-2]

    gap_pct = abs(cur_close - cur_vwap) / (cur_vwap + 1e-9) * 100

    if prev_close < prev_vwap and cur_close > cur_vwap:
        confidence = min(1.0, 0.5 + gap_pct / 2)
        return SignalResult(ticker, "call", "VWAP", round(confidence, 2),
                            f"VWAP reclaim — price crossed above (gap={gap_pct:.2f}%)")

    if prev_close > prev_vwap and cur_close < cur_vwap:
        confidence = min(1.0, 0.5 + gap_pct / 2)
        return SignalResult(ticker, "put", "VWAP", round(confidence, 2),
                            f"VWAP rejection — price crossed below (gap={gap_pct:.2f}%)")

    return SignalResult(ticker, None, "VWAP", 0.0,
                        f"VWAP neutral (gap={gap_pct:.2f}%)")


# ---------------------------------------------------------------------------
# Composite signal aggregator
# ---------------------------------------------------------------------------

_STRATEGY_WEIGHTS = {
    "RSI":  1.0,
    "MACD": 1.0,
    "BB":   0.8,
    "VWAP": 1.2,
}


def run_all_strategies(ticker: str, df: pd.DataFrame) -> CompositeSignal:
    """
    Run every strategy and combine results into a single composite signal.

    Voting: weighted sum of signed confidence (positive = call, negative = put).
    A direction is returned only when the composite exceeds the 0.5 threshold.
    """
    runners = [rsi_strategy, macd_strategy, bollinger_strategy, vwap_strategy]
    signals = [fn(ticker, df) for fn in runners]

    weighted_sum   = 0.0
    total_weight   = 0.0

    for sig in signals:
        w = _STRATEGY_WEIGHTS.get(sig.strategy, 1.0)
        if sig.direction == "call":
            weighted_sum += w * sig.confidence
        elif sig.direction == "put":
            weighted_sum -= w * sig.confidence
        total_weight += w

    normalised = weighted_sum / total_weight if total_weight else 0.0

    if normalised > 0.1:
        direction  = "call"
        confidence = normalised
    elif normalised < -0.1:
        direction  = "put"
        confidence = abs(normalised)
    else:
        direction  = None
        confidence = abs(normalised)

    return CompositeSignal(
        ticker=ticker,
        direction=direction,
        confidence=round(confidence, 3),
        signals=signals,
    )
