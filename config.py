import os
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Alpaca API — paper trading by default; flip ALPACA_PAPER=false for live
# Get keys at https://alpaca.markets
# ---------------------------------------------------------------------------
ALPACA_API_KEY    = os.getenv("ALPACA_API_KEY", "")
ALPACA_SECRET_KEY = os.getenv("ALPACA_SECRET_KEY", "")
ALPACA_PAPER      = os.getenv("ALPACA_PAPER", "true").lower() != "false"

ALPACA_BASE_URL = (
    "https://paper-api.alpaca.markets"
    if ALPACA_PAPER
    else "https://api.alpaca.markets"
)

# ---------------------------------------------------------------------------
# Universe — tickers to scan each session
# ---------------------------------------------------------------------------
WATCHLIST = [
    "SPY", "QQQ", "AAPL", "TSLA", "NVDA",
    "AMZN", "META", "MSFT", "AMD", "GOOGL",
]

# ---------------------------------------------------------------------------
# Strategy parameters
# ---------------------------------------------------------------------------
RSI_PERIOD       = 14
RSI_OVERSOLD     = 30
RSI_OVERBOUGHT   = 70

MACD_FAST        = 12
MACD_SLOW        = 26
MACD_SIGNAL      = 9

BB_PERIOD        = 20
BB_STD           = 2.0

# Minimum implied volatility rank to consider a trade (0–100)
MIN_IV_RANK      = 20

# ---------------------------------------------------------------------------
# Options contract selection
# ---------------------------------------------------------------------------
MIN_DELTA        = 0.30   # minimum absolute delta for selected contract
MAX_DELTA        = 0.55   # maximum absolute delta
MIN_OPEN_INTEREST = 100
MIN_VOLUME        = 50
# Target DTE range for day-trade / short-term plays
MIN_DTE          = 1
MAX_DTE          = 14

# ---------------------------------------------------------------------------
# Risk management
# ---------------------------------------------------------------------------
MAX_POSITION_PCT = 0.05   # max 5% of portfolio per trade
MAX_DAILY_LOSS_PCT = 0.02 # halt trading if down 2% on the day
STOP_LOSS_PCT    = 0.30   # exit option if down 30% from entry
PROFIT_TARGET_PCT = 0.50  # take profit at 50% gain

# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------
DRY_RUN          = os.getenv("DRY_RUN", "true").lower() != "false"
LOG_LEVEL        = os.getenv("LOG_LEVEL", "INFO")
