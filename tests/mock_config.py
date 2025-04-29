"""
Mock configuration class for unit tests
"""


class MockTradingConfig:
    """A mock configuration class for unit testing that allows direct attribute setting."""

    def __init__(self):
        """Initialize with default test values."""
        # General Settings
        self.SYMBOLS = ['TQQQ', 'SQQQ', 'AAPL', 'MSFT', 'GBPUSD=X']
        self.TIMEFRAME = '1 min'
        self.ACCOUNT_BALANCE = 100000.0
        self.RISK_PER_TRADE = 0.01

        # Stop Loss & Take Profit
        self.USE_ATR_EXIT = True
        self.ATR_PERIOD = 14
        self.ATR_STOP_LOSS_MULTIPLIER = 2.5
        self.ATR_TAKE_PROFIT_MULTIPLIER = 3.0
        self.USE_ATR_TRAILING_STOP = True
        self.ATR_TRAILING_STOP_MULTIPLIER = 3.0
        self.STOP_LOSS_PCT = 0.01
        self.TAKE_PROFIT_PCT = 0.02

        # Position Sizing
        self.MAX_POSITION_PCT = 1.0

        # Technical Indicators
        self.RSI_PERIOD = 14
        self.RSI_OVERSOLD = 30
        self.RSI_OVERBOUGHT = 70
        self.SMA_SHORT = 20
        self.SMA_LONG = 50
        self.USE_MFI = True
        self.MFI_PERIOD = 14
        self.MFI_OVERSOLD = 20
        self.MFI_OVERBOUGHT = 80
        self.USE_VWAP = True
        self.VWAP_PERIOD = 'D'
        self.VWAP_DEVIATION_PCT = 0.01

        # Volume Filter
        self.USE_VOLUME_FILTER = True
        self.VOLUME_FILTER_THRESHOLD = 1.5
        self.VOLUME_FILTER_PERIOD = 20

        # Time-Based Filters
        self.USE_VOLATILITY_TIME_FILTER = True
        self.TRADING_HOURS_START = "09:30"
        self.TRADING_HOURS_END = "16:00"
        self.AVOID_FIRST_MINUTES = 5
        self.AVOID_LAST_MINUTES = 5
        self.MARKET_OPEN_TIME = "09:30"
        self.MARKET_CLOSE_TIME = "16:00"

        # Strategy Combination Logic
        self.REQUIRE_MULTIPLE_SIGNALS = False
        self.MINIMUM_SIGNALS_REQUIRED = 2

        # Data Sources
        self.USE_ALPHA_VANTAGE_FOR_FOREX = True
        self.ALPHA_VANTAGE_API_KEY = "test_key"
        self.ALPHA_VANTAGE_RETRY_DELAY = 60

        # Backtesting Settings
        self.BACKTEST_START = "2025-04-01"
        self.BACKTEST_END = "2025-04-15"

        # Live Trading Settings
        self.LIVE_TRADING_POLL_INTERVAL_SECONDS = 60
        self.USE_INDICATOR_SELL_SIGNALS = True
        self.TRADE_ONLY_REGULAR_HOURS = True

        # Symbol-specific parameters
        self.SYMBOL_PARAMS = {}

        # Add lowercase attribute mirrors to support both access patterns
        self.symbols = self.SYMBOLS
        self.timeframe = self.TIMEFRAME
        self.account_balance = self.ACCOUNT_BALANCE
        self.risk_per_trade = self.RISK_PER_TRADE
        self.use_atr_exit = self.USE_ATR_EXIT
        self.atr_period = self.ATR_PERIOD
        self.atr_stop_loss_multiplier = self.ATR_STOP_LOSS_MULTIPLIER
        self.atr_take_profit_multiplier = self.ATR_TAKE_PROFIT_MULTIPLIER
        self.use_atr_trailing_stop = self.USE_ATR_TRAILING_STOP
        self.atr_trailing_stop_multiplier = self.ATR_TRAILING_STOP_MULTIPLIER
        self.stop_loss_pct = self.STOP_LOSS_PCT
        self.take_profit_pct = self.TAKE_PROFIT_PCT
        self.max_position_pct = self.MAX_POSITION_PCT
        self.rsi_period = self.RSI_PERIOD
        self.rsi_oversold = self.RSI_OVERSOLD
        self.rsi_overbought = self.RSI_OVERBOUGHT
        self.sma_short = self.SMA_SHORT
        self.sma_long = self.SMA_LONG
        self.use_mfi = self.USE_MFI
        self.mfi_period = self.MFI_PERIOD
        self.mfi_oversold = self.MFI_OVERSOLD
        self.mfi_overbought = self.MFI_OVERBOUGHT
        self.use_vwap = self.USE_VWAP
        self.vwap_period = self.VWAP_PERIOD
        self.vwap_deviation_pct = self.VWAP_DEVIATION_PCT
        self.use_volume_filter = self.USE_VOLUME_FILTER
        self.volume_filter_threshold = self.VOLUME_FILTER_THRESHOLD
        self.volume_filter_period = self.VOLUME_FILTER_PERIOD
        self.use_volatility_time_filter = self.USE_VOLATILITY_TIME_FILTER
        self.trading_hours_start = self.TRADING_HOURS_START
        self.trading_hours_end = self.TRADING_HOURS_END
        self.avoid_first_minutes = self.AVOID_FIRST_MINUTES
        self.avoid_last_minutes = self.AVOID_LAST_MINUTES
        self.require_multiple_signals = self.REQUIRE_MULTIPLE_SIGNALS
        self.minimum_signals_required = self.MINIMUM_SIGNALS_REQUIRED
        self.use_alpha_vantage_for_forex = self.USE_ALPHA_VANTAGE_FOR_FOREX
        self.alpha_vantage_api_key = self.ALPHA_VANTAGE_API_KEY
        self.alpha_vantage_retry_delay = self.ALPHA_VANTAGE_RETRY_DELAY
        self.backtest_start = self.BACKTEST_START
        self.backtest_end = self.BACKTEST_END
        self.live_trading_poll_interval_seconds = self.LIVE_TRADING_POLL_INTERVAL_SECONDS
        self.use_indicator_sell_signals = self.USE_INDICATOR_SELL_SIGNALS
        self.trade_only_regular_hours = self.TRADE_ONLY_REGULAR_HOURS
        self.symbol_params = self.SYMBOL_PARAMS

    def get_symbol_param(self, symbol: str, param_name: str, default_value=None):
        """Mock implementation of get_symbol_param."""
        if hasattr(self, param_name):
            return getattr(self, param_name)
        return default_value
