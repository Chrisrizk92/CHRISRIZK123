"""
Options chain analysis — contract selection, Greeks filtering, and IV metrics.

Uses Yahoo Finance option chains (via data_fetcher) and applies config-defined
filters to surface the best-fit contract for a given direction signal.
"""
import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

import config
from data_fetcher import get_options_chain, get_current_price, get_iv_rank

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class OptionsContract:
    ticker:           str
    symbol:           str        # OCC option symbol  e.g. AAPL250117C00150000
    expiration:       str        # YYYY-MM-DD
    dte:              int
    strike:           float
    option_type:      str        # 'call' | 'put'
    last_price:       float
    bid:              float
    ask:              float
    mid:              float
    delta:            Optional[float]
    gamma:            Optional[float]
    theta:            Optional[float]
    vega:             Optional[float]
    implied_vol:      float
    open_interest:    int
    volume:           int
    iv_rank:          Optional[float]

    @property
    def spread_pct(self) -> float:
        return (self.ask - self.bid) / (self.mid + 1e-9) * 100

    def __str__(self) -> str:
        return (
            f"{self.symbol}  ${self.mid:.2f}  "
            f"Δ={self.delta:.2f}  IV={self.implied_vol*100:.1f}%  "
            f"DTE={self.dte}  OI={self.open_interest}"
        )


# ---------------------------------------------------------------------------
# Black-Scholes Greeks (fallback when yfinance doesn't return them)
# ---------------------------------------------------------------------------

def _bs_greeks(
    S: float, K: float, T: float, r: float, sigma: float, option_type: str
) -> dict[str, float]:
    """Return delta, gamma, theta, vega via Black-Scholes."""
    if T <= 0 or sigma <= 0:
        return {"delta": 0.0, "gamma": 0.0, "theta": 0.0, "vega": 0.0}

    d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        delta = norm.cdf(d1)
        theta = (
            -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
            - r * K * np.exp(-r * T) * norm.cdf(d2)
        ) / 365
    else:
        delta = norm.cdf(d1) - 1
        theta = (
            -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
            + r * K * np.exp(-r * T) * norm.cdf(-d2)
        ) / 365

    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    vega  = S * norm.pdf(d1) * np.sqrt(T) / 100

    return {
        "delta": round(delta, 4),
        "gamma": round(gamma, 6),
        "theta": round(theta, 4),
        "vega":  round(vega,  4),
    }


# ---------------------------------------------------------------------------
# Contract selection
# ---------------------------------------------------------------------------

def select_contract(
    ticker: str,
    direction: str,   # 'call' | 'put'
    current_price: Optional[float] = None,
    risk_free_rate: float = 0.05,
) -> Optional[OptionsContract]:
    """
    Pull the options chain and return the single best-fit contract for the
    given direction, applying delta, DTE, liquidity, and spread filters.

    Returns None if no suitable contract exists.
    """
    if current_price is None:
        try:
            current_price = get_current_price(ticker)
        except Exception as e:
            logger.error("Cannot fetch price for %s: %s", ticker, e)
            return None

    chain = get_options_chain(ticker, min_dte=config.MIN_DTE, max_dte=config.MAX_DTE)
    df = chain.get("calls" if direction == "call" else "puts", pd.DataFrame())

    if df.empty:
        logger.warning("No %s contracts found for %s in DTE range", direction, ticker)
        return None

    # ---- liquidity filters ------------------------------------------------
    if "openInterest" in df.columns:
        df = df[df["openInterest"] >= config.MIN_OPEN_INTEREST]
    if "volume" in df.columns:
        df = df[df["volume"] >= config.MIN_VOLUME]

    # ---- delta filter (compute BS delta when missing) ---------------------
    if "delta" not in df.columns or df["delta"].isna().all():
        df["delta"] = df.apply(
            lambda row: _bs_greeks(
                S=current_price,
                K=row["strike"],
                T=row["dte"] / 365,
                r=risk_free_rate,
                sigma=row.get("impliedVolatility", 0.3),
                option_type=direction,
            )["delta"],
            axis=1,
        )

    df["abs_delta"] = df["delta"].abs()
    df = df[(df["abs_delta"] >= config.MIN_DELTA) & (df["abs_delta"] <= config.MAX_DELTA)]

    if df.empty:
        logger.info("No contracts within delta range [%.2f, %.2f] for %s",
                    config.MIN_DELTA, config.MAX_DELTA, ticker)
        return None

    # ---- spread filter (prefer tight bid/ask) -----------------------------
    df["mid"] = (df["bid"] + df["ask"]) / 2
    df = df[df["bid"] > 0]   # drop zero-bid contracts

    # ---- score: prefer delta close to 0.40, tight spread, liquid --------
    df["delta_score"]  = -abs(df["abs_delta"] - 0.40)
    df["spread_score"] = -(df["ask"] - df["bid"]) / (df["mid"] + 1e-9)
    df["oi_score"]     = np.log1p(df.get("openInterest", 0))
    df["score"]        = df["delta_score"] + df["spread_score"] * 0.5 + df["oi_score"] * 0.1

    best = df.sort_values("score", ascending=False).iloc[0]

    # ---- compute full Greeks for the chosen contract ----------------------
    T = best["dte"] / 365
    iv = float(best.get("impliedVolatility", 0.30))
    greeks = _bs_greeks(
        S=current_price, K=float(best["strike"]),
        T=T, r=risk_free_rate, sigma=iv, option_type=direction
    )

    iv_rank = get_iv_rank(ticker)

    contract = OptionsContract(
        ticker=ticker,
        symbol=str(best.get("contractSymbol", f"{ticker}_{direction}_{best['strike']}")),
        expiration=str(best["expiration"]),
        dte=int(best["dte"]),
        strike=float(best["strike"]),
        option_type=direction,
        last_price=float(best.get("lastPrice", best["mid"])),
        bid=float(best["bid"]),
        ask=float(best["ask"]),
        mid=float(best["mid"]),
        delta=greeks["delta"],
        gamma=greeks["gamma"],
        theta=greeks["theta"],
        vega=greeks["vega"],
        implied_vol=iv,
        open_interest=int(best.get("openInterest", 0)),
        volume=int(best.get("volume", 0)),
        iv_rank=iv_rank,
    )

    logger.info("Selected contract: %s", contract)
    return contract


# ---------------------------------------------------------------------------
# Quick chain summary (for notebook / dashboard use)
# ---------------------------------------------------------------------------

def summarise_chain(ticker: str) -> dict[str, pd.DataFrame]:
    """
    Return a cleaned, human-readable summary of the near-term options chain
    for interactive inspection.
    """
    price = get_current_price(ticker)
    chain = get_options_chain(ticker, min_dte=config.MIN_DTE, max_dte=config.MAX_DTE)
    result = {}
    display_cols = [
        "expiration", "dte", "strike", "lastPrice", "bid", "ask",
        "impliedVolatility", "delta", "volume", "openInterest",
    ]
    for side, df in chain.items():
        if df.empty:
            result[side] = df
            continue
        cols = [c for c in display_cols if c in df.columns]
        summary = df[cols].copy()
        summary.insert(0, "underlying_price", round(price, 2))
        result[side] = summary.sort_values(["expiration", "strike"]).reset_index(drop=True)
    return result
