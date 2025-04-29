"""
Configuration Module for the Trading Bot.

Defines settings for trading parameters, API connections,
technical indicators, and backtesting.
"""
import os
from dataclasses import dataclass, field
from typing import List, Union, Dict, Any
from datetime import date, timedelta
import logging

import yaml

# Set up the root logger
logging.basicConfig(
    level=logging.DEBUG,  # Change to DEBUG to see detailed logs
    format='%(asctime)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

# Default configuration values
DEFAULT_CONFIG: Dict[str, Any] = {
    # General Settings
    'SYMBOLS': ['TQQQ', 'SQQQ', 'SPY', 'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'GBPUSD=X'],
    'TIMEFRAME': '1 min',  # e.g., '1 min', '5 mins', '15 mins', '1 hour', '1 day'
    'ACCOUNT_BALANCE': 100000.0,
    'RISK_PER_TRADE': 0.001,  # Reduced from 0.01 to 0.001 (0.1%) for more conservative position sizing
    'MAX_CONCURRENT_POSITIONS': 5,  # Maximum number of concurrent positions

    # Stop Loss & Take Profit (ATR based)
    'USE_ATR_EXIT': True,
    'ATR_PERIOD': 14,
    'ATR_STOP_LOSS_MULTIPLIER': 3.0,  # Increased from 2.5 for less sensitive stops
    'ATR_TAKE_PROFIT_MULTIPLIER': 3.5,  # Adjusted for better risk-reward ratio
    'USE_ATR_TRAILING_STOP': True,  # Enable ATR trailing stop
    'ATR_TRAILING_STOP_MULTIPLIER': 3.5,  # Increased to let winners run longer
    'MIN_RISK_REWARD_RATIO': 1.5,  # Minimum risk-reward ratio required for trade entry

    # Data Sources
    'USE_ALPHA_VANTAGE_FOR_FOREX': True,  # Use Alpha Vantage as primary/fallback for forex
    'ALPHA_VANTAGE_API_KEY': 'WLDO2GI6P3DPWBCH',  # Alpha Vantage API key
    'ALPHA_VANTAGE_RETRY_DELAY': 60,  # Seconds to wait between Alpha Vantage API calls (for rate limits)

    # Alternative Fixed Percentage Exits (Used if USE_ATR_EXIT is False)
    'STOP_LOSS_PCT': 0.01,  # Fixed 1% stop loss
    'TAKE_PROFIT_PCT': 0.02,  # Fixed 2% take profit

    # Position Sizing
    'MAX_POSITION_PCT': 1.0,  # Maximum position size as % of portfolio (1.0 = no limit beyond risk)

    # Interactive Brokers Connection
    'IB_HOST': '127.0.0.1',
    'IB_PORT': 4002,  # 4001 for TWS, 4002 for Gateway default
    'IB_CLIENT_ID': 2,
    'IB_ACCOUNT_ID': 'U5230687',  # Specify the account to trade

    # Technical Indicators
    'RSI_PERIOD': 14,
    'RSI_OVERSOLD': 30,
    'RSI_OVERBOUGHT': 70,
    'SMA_SHORT': 20,
    'SMA_LONG': 50,
    'USE_MFI': True,
    'MFI_PERIOD': 14,
    'MFI_OVERSOLD': 20,
    'MFI_OVERBOUGHT': 80,
    'USE_VWAP': True,
    # VWAP period: Integer for number of bars, 'D' for daily reset, 'W' for weekly reset
    'VWAP_PERIOD': 'D',
    'VWAP_DEVIATION_PCT': 0.01,

    # Volume Filter
    'USE_VOLUME_FILTER': True,  # Enable volume filter to reduce false signals
    'VOLUME_FILTER_THRESHOLD': 1.5,  # Minimum volume multiple compared to N-period average
    'VOLUME_FILTER_PERIOD': 20,  # Period for volume moving average

    # Time-Based Filters
    'USE_VOLATILITY_TIME_FILTER': True,  # Enable time-based trading to avoid low-volatility periods
    'TRADING_HOURS_START': '09:30',  # Format: "HH:MM" in local exchange time
    'TRADING_HOURS_END': '16:00',    # Format: "HH:MM" in local exchange time
    'AVOID_FIRST_MINUTES': 5,        # Avoid trading in first N minutes of session
    'AVOID_LAST_MINUTES': 5,         # Avoid trading in last N minutes of session

    # Strategy Combination Logic
    'REQUIRE_MULTIPLE_SIGNALS': True,  # Changed to True to require multiple strategies to align for entry
    'MINIMUM_SIGNALS_REQUIRED': 1,      # But keep minimum at 1 to avoid missing opportunities

    # Symbol-specific parameter overrides
    'SYMBOL_PARAMS': {
        # Optimized settings for TQQQ based on backtest results
        'TQQQ': {
            'RSI_OVERSOLD': 35,         # Less sensitive to avoid whipsaws
            'RSI_OVERBOUGHT': 65,       # Less sensitive to avoid premature exits
            'MFI_OVERSOLD': 25,         # Less sensitive for stronger confirmation
            'MFI_OVERBOUGHT': 75,       # Less sensitive for stronger confirmation
            'VOLUME_FILTER_THRESHOLD': 1.8,  # Higher volume requirement for more reliable signals
            'ATR_STOP_LOSS_MULTIPLIER': 3.6, # Wider stop for this volatile ETF
            'ATR_TAKE_PROFIT_MULTIPLIER': 4.2, # Higher reward target
            'ATR_TRAILING_STOP_MULTIPLIER': 4.68, # Allow for more price movement
            'VWAP_DEVIATION_PCT': 0.0115,  # Slightly wider VWAP bands
            'MIN_RISK_REWARD_RATIO': 2.0,  # Higher risk-reward requirement for this volatile ETF
        },
        # Optimized settings for SQQQ
        'SQQQ': {
            'RSI_OVERSOLD': 35,
            'RSI_OVERBOUGHT': 65,
            'MFI_OVERSOLD': 25,
            'MFI_OVERBOUGHT': 75,
            'VOLUME_FILTER_THRESHOLD': 1.8,
            'ATR_STOP_LOSS_MULTIPLIER': 3.4,
            'ATR_TAKE_PROFIT_MULTIPLIER': 4.0,
            'ATR_TRAILING_STOP_MULTIPLIER': 4.5,
            'VWAP_DEVIATION_PCT': 0.0115,
            'MIN_RISK_REWARD_RATIO': 2.0,  # Higher risk-reward requirement for this volatile ETF
        },
        # Optimized settings for SPY
        'SPY': {
            'RSI_OVERSOLD': 40,        # Less sensitive for this less volatile ETF
            'RSI_OVERBOUGHT': 60,      # Less sensitive for this less volatile ETF
            'MFI_OVERSOLD': 30,
            'MFI_OVERBOUGHT': 70,
            'VOLUME_FILTER_THRESHOLD': 1.3,
            'ATR_STOP_LOSS_MULTIPLIER': 2.8,
            'ATR_TAKE_PROFIT_MULTIPLIER': 3.2,
            'ATR_TRAILING_STOP_MULTIPLIER': 3.5,
            'VWAP_DEVIATION_PCT': 0.007, # Tighter bands for less volatile ETF
        },
        # Optimized settings for tech stocks
        'AAPL': {
            'RSI_OVERSOLD': 35,
            'RSI_OVERBOUGHT': 65,
            'MFI_OVERSOLD': 25,
            'MFI_OVERBOUGHT': 75,
            'ATR_STOP_LOSS_MULTIPLIER': 3.2,
            'ATR_TAKE_PROFIT_MULTIPLIER': 3.8,
        },
        'MSFT': {
            'RSI_OVERSOLD': 35,
            'RSI_OVERBOUGHT': 65,
            'MFI_OVERSOLD': 25,
            'MFI_OVERBOUGHT': 75,
            'ATR_STOP_LOSS_MULTIPLIER': 3.2,
            'ATR_TAKE_PROFIT_MULTIPLIER': 3.8,
        },
        'GOOGL': {
            'RSI_OVERSOLD': 35,
            'RSI_OVERBOUGHT': 65,
            'MFI_OVERSOLD': 25,
            'MFI_OVERBOUGHT': 75,
            'ATR_STOP_LOSS_MULTIPLIER': 3.2,
            'ATR_TAKE_PROFIT_MULTIPLIER': 3.8,
        },
        'AMZN': {
            'RSI_OVERSOLD': 35,
            'RSI_OVERBOUGHT': 65,
            'MFI_OVERSOLD': 25,
            'MFI_OVERBOUGHT': 75,
            'ATR_STOP_LOSS_MULTIPLIER': 3.3,
            'ATR_TAKE_PROFIT_MULTIPLIER': 3.9,
        },
        # Example for forex pair specific settings (often need different parameters)
        'GBPUSD=X': {
            'RSI_OVERSOLD': 35,  # Less sensitive to avoid whipsaws in forex
            'RSI_OVERBOUGHT': 65, # Less sensitive to avoid whipsaws in forex
            'MFI_OVERSOLD': 25,   # Less sensitive for forex
            'MFI_OVERBOUGHT': 75, # Less sensitive for forex
            'VWAP_DEVIATION_PCT': 0.005, # Tighter bands for forex
            'VOLUME_FILTER_THRESHOLD': 1.2,  # Lower volume requirement for forex
            'ATR_STOP_LOSS_MULTIPLIER': 2.5,  # Tighter stop for forex
            'ATR_TAKE_PROFIT_MULTIPLIER': 3.0,  # Closer take profit for forex
        }
    },

    # Backtesting Settings
    'BACKTEST_START': (date.today() - timedelta(days=60)).strftime('%Y-%m-%d'),  # Extended from 20 to 60 days
    'BACKTEST_END': date.today().strftime('%Y-%m-%d'),

    # Live Trading Settings
    'LIVE_TRADING_POLL_INTERVAL_SECONDS': 60,
    'USE_INDICATOR_SELL_SIGNALS': True,
    'TRADE_ONLY_REGULAR_HOURS': True,
}

@dataclass
class TradingConfig:
    """Configuration settings for the trading bot."""
    # General Settings
    symbols: List[str] = field(default_factory=lambda: DEFAULT_CONFIG['SYMBOLS'])
    timeframe: str = DEFAULT_CONFIG['TIMEFRAME']
    account_balance: float = DEFAULT_CONFIG['ACCOUNT_BALANCE']
    risk_per_trade: float = DEFAULT_CONFIG['RISK_PER_TRADE']
    max_concurrent_positions: int = DEFAULT_CONFIG['MAX_CONCURRENT_POSITIONS']

    # Stop Loss & Take Profit
    use_atr_exit: bool = DEFAULT_CONFIG['USE_ATR_EXIT']
    atr_period: int = DEFAULT_CONFIG['ATR_PERIOD']
    atr_stop_loss_multiplier: float = DEFAULT_CONFIG['ATR_STOP_LOSS_MULTIPLIER']
    atr_take_profit_multiplier: float = DEFAULT_CONFIG['ATR_TAKE_PROFIT_MULTIPLIER']
    use_atr_trailing_stop: bool = DEFAULT_CONFIG['USE_ATR_TRAILING_STOP']
    atr_trailing_stop_multiplier: float = DEFAULT_CONFIG['ATR_TRAILING_STOP_MULTIPLIER']
    stop_loss_pct: float = DEFAULT_CONFIG['STOP_LOSS_PCT']
    take_profit_pct: float = DEFAULT_CONFIG['TAKE_PROFIT_PCT']
    min_risk_reward_ratio: float = DEFAULT_CONFIG['MIN_RISK_REWARD_RATIO']

    # Position Sizing
    max_position_pct: float = DEFAULT_CONFIG['MAX_POSITION_PCT']

    # Interactive Brokers Connection
    ib_host: str = DEFAULT_CONFIG['IB_HOST']
    ib_port: int = DEFAULT_CONFIG['IB_PORT']
    ib_client_id: int = DEFAULT_CONFIG['IB_CLIENT_ID']
    ib_account_id: str = DEFAULT_CONFIG['IB_ACCOUNT_ID']

    # Technical Indicators
    rsi_period: int = DEFAULT_CONFIG['RSI_PERIOD']
    rsi_oversold: int = DEFAULT_CONFIG['RSI_OVERSOLD']
    rsi_overbought: int = DEFAULT_CONFIG['RSI_OVERBOUGHT']
    sma_short: int = DEFAULT_CONFIG['SMA_SHORT']
    sma_long: int = DEFAULT_CONFIG['SMA_LONG']
    use_mfi: bool = DEFAULT_CONFIG['USE_MFI']
    mfi_period: int = DEFAULT_CONFIG['MFI_PERIOD']
    mfi_oversold: int = DEFAULT_CONFIG['MFI_OVERSOLD']
    mfi_overbought: int = DEFAULT_CONFIG['MFI_OVERBOUGHT']
    use_vwap: bool = DEFAULT_CONFIG['USE_VWAP']
    vwap_period: Union[int, str] = DEFAULT_CONFIG['VWAP_PERIOD']
    vwap_deviation_pct: float = DEFAULT_CONFIG['VWAP_DEVIATION_PCT']

    # Volume Filter
    use_volume_filter: bool = DEFAULT_CONFIG['USE_VOLUME_FILTER']
    volume_filter_threshold: float = DEFAULT_CONFIG['VOLUME_FILTER_THRESHOLD']
    volume_filter_period: int = DEFAULT_CONFIG['VOLUME_FILTER_PERIOD']

    # Time-Based Filters
    use_volatility_time_filter: bool = DEFAULT_CONFIG['USE_VOLATILITY_TIME_FILTER']
    trading_hours_start: str = DEFAULT_CONFIG['TRADING_HOURS_START']
    trading_hours_end: str = DEFAULT_CONFIG['TRADING_HOURS_END']
    avoid_first_minutes: int = DEFAULT_CONFIG['AVOID_FIRST_MINUTES']
    avoid_last_minutes: int = DEFAULT_CONFIG['AVOID_LAST_MINUTES']

    # Strategy Combination Logic
    require_multiple_signals: bool = DEFAULT_CONFIG['REQUIRE_MULTIPLE_SIGNALS']
    minimum_signals_required: int = DEFAULT_CONFIG['MINIMUM_SIGNALS_REQUIRED']

    # Data Sources
    use_alpha_vantage_for_forex: bool = DEFAULT_CONFIG['USE_ALPHA_VANTAGE_FOR_FOREX']
    alpha_vantage_api_key: str = DEFAULT_CONFIG['ALPHA_VANTAGE_API_KEY']
    alpha_vantage_retry_delay: int = DEFAULT_CONFIG['ALPHA_VANTAGE_RETRY_DELAY']

    # Symbol-specific parameters
    symbol_params: Dict[str, Dict[str, Any]] = field(default_factory=lambda: DEFAULT_CONFIG.get('SYMBOL_PARAMS', {}))

    # Backtesting Settings
    backtest_start: str = DEFAULT_CONFIG['BACKTEST_START']
    backtest_end: str = DEFAULT_CONFIG['BACKTEST_END']

    # Live Trading Settings
    live_trading_poll_interval_seconds: int = DEFAULT_CONFIG['LIVE_TRADING_POLL_INTERVAL_SECONDS']
    use_indicator_sell_signals: bool = DEFAULT_CONFIG['USE_INDICATOR_SELL_SIGNALS']
    trade_only_regular_hours: bool = DEFAULT_CONFIG['TRADE_ONLY_REGULAR_HOURS']

    def __init__(self):
        """Initialize TradingConfig with default values, then overrides from config.yaml."""
        # Initialize all attributes with default values
        self.symbols = DEFAULT_CONFIG['SYMBOLS']
        self.timeframe = DEFAULT_CONFIG['TIMEFRAME']
        self.account_balance = DEFAULT_CONFIG['ACCOUNT_BALANCE']
        self.risk_per_trade = DEFAULT_CONFIG['RISK_PER_TRADE']
        self.max_concurrent_positions = DEFAULT_CONFIG['MAX_CONCURRENT_POSITIONS']

        self.use_atr_exit = DEFAULT_CONFIG['USE_ATR_EXIT']
        self.atr_period = DEFAULT_CONFIG['ATR_PERIOD']
        self.atr_stop_loss_multiplier = DEFAULT_CONFIG['ATR_STOP_LOSS_MULTIPLIER']
        self.atr_take_profit_multiplier = DEFAULT_CONFIG['ATR_TAKE_PROFIT_MULTIPLIER']
        self.use_atr_trailing_stop = DEFAULT_CONFIG['USE_ATR_TRAILING_STOP']
        self.atr_trailing_stop_multiplier = DEFAULT_CONFIG['ATR_TRAILING_STOP_MULTIPLIER']
        self.stop_loss_pct = DEFAULT_CONFIG['STOP_LOSS_PCT']
        self.take_profit_pct = DEFAULT_CONFIG['TAKE_PROFIT_PCT']
        self.min_risk_reward_ratio = DEFAULT_CONFIG['MIN_RISK_REWARD_RATIO']

        self.max_position_pct = DEFAULT_CONFIG['MAX_POSITION_PCT']

        self.ib_host = DEFAULT_CONFIG['IB_HOST']
        self.ib_port = DEFAULT_CONFIG['IB_PORT']
        self.ib_client_id = DEFAULT_CONFIG['IB_CLIENT_ID']
        self.ib_account_id = DEFAULT_CONFIG['IB_ACCOUNT_ID']

        self.rsi_period = DEFAULT_CONFIG['RSI_PERIOD']
        self.rsi_oversold = DEFAULT_CONFIG['RSI_OVERSOLD']
        self.rsi_overbought = DEFAULT_CONFIG['RSI_OVERBOUGHT']
        self.sma_short = DEFAULT_CONFIG['SMA_SHORT']
        self.sma_long = DEFAULT_CONFIG['SMA_LONG']
        self.use_mfi = DEFAULT_CONFIG['USE_MFI']
        self.mfi_period = DEFAULT_CONFIG['MFI_PERIOD']
        self.mfi_oversold = DEFAULT_CONFIG['MFI_OVERSOLD']
        self.mfi_overbought = DEFAULT_CONFIG['MFI_OVERBOUGHT']
        self.use_vwap = DEFAULT_CONFIG['USE_VWAP']
        self.vwap_period = DEFAULT_CONFIG['VWAP_PERIOD']
        self.vwap_deviation_pct = DEFAULT_CONFIG['VWAP_DEVIATION_PCT']

        # Volume filter parameters
        self.use_volume_filter = DEFAULT_CONFIG['USE_VOLUME_FILTER']
        self.volume_filter_threshold = DEFAULT_CONFIG['VOLUME_FILTER_THRESHOLD']
        self.volume_filter_period = DEFAULT_CONFIG['VOLUME_FILTER_PERIOD']

        # Time-based filters parameters
        self.use_volatility_time_filter = DEFAULT_CONFIG['USE_VOLATILITY_TIME_FILTER']
        self.trading_hours_start = DEFAULT_CONFIG['TRADING_HOURS_START']
        self.trading_hours_end = DEFAULT_CONFIG['TRADING_HOURS_END']
        self.avoid_first_minutes = DEFAULT_CONFIG['AVOID_FIRST_MINUTES']
        self.avoid_last_minutes = DEFAULT_CONFIG['AVOID_LAST_MINUTES']

        # Strategy combination logic parameters
        self.require_multiple_signals = DEFAULT_CONFIG['REQUIRE_MULTIPLE_SIGNALS']
        self.minimum_signals_required = DEFAULT_CONFIG['MINIMUM_SIGNALS_REQUIRED']

        self.use_alpha_vantage_for_forex = DEFAULT_CONFIG['USE_ALPHA_VANTAGE_FOR_FOREX']
        self.alpha_vantage_api_key = DEFAULT_CONFIG['ALPHA_VANTAGE_API_KEY']
        self.alpha_vantage_retry_delay = DEFAULT_CONFIG['ALPHA_VANTAGE_RETRY_DELAY']

        # Symbol-specific parameters
        self.symbol_params = DEFAULT_CONFIG.get('SYMBOL_PARAMS', {})

        self.backtest_start = DEFAULT_CONFIG['BACKTEST_START']
        self.backtest_end = DEFAULT_CONFIG['BACKTEST_END']

        self.live_trading_poll_interval_seconds = DEFAULT_CONFIG['LIVE_TRADING_POLL_INTERVAL_SECONDS']
        self.use_indicator_sell_signals = DEFAULT_CONFIG['USE_INDICATOR_SELL_SIGNALS']
        self.trade_only_regular_hours = DEFAULT_CONFIG['TRADE_ONLY_REGULAR_HOURS']

        # Now load values from config.yaml if it exists
        self._load_from_yaml()

    def _load_from_yaml(self, config_path: str = 'config.yaml') -> None:
        """Load configuration from a YAML file if it exists.

        Args:
            config_path: Path to the configuration file (default: 'config.yaml')
        """
        if not os.path.exists(config_path):
            logger.warning("Configuration file %s not found. Using default settings.", config_path)
            return

        try:
            with open(config_path, 'r', encoding='utf-8') as file:
                yaml_config = yaml.safe_load(file)

            if not yaml_config:
                logger.warning("Empty configuration file %s. Using default settings.", config_path)
                return

            logger.info("Loading configuration from %s", config_path)

            # Update attributes from YAML config
            for key, value in yaml_config.items():
                if hasattr(self, key):
                    setattr(self, key, value)
                else:
                    logger.warning("Unknown configuration parameter in %s: %s", config_path, key)

            logger.info("Configuration loaded successfully")

        except (yaml.YAMLError, IOError) as e:
            logger.error("Error loading configuration from %s: %s", config_path, str(e))
            logger.warning("Using default configuration settings")

    def get_symbol_param(self, symbol: str, param_name: str, default_value: Any = None) -> Any:
        """Get a parameter for a specific symbol, falling back to the global setting if not found.

        Args:
            symbol: The trading symbol (e.g., 'TQQQ', 'GBPUSD=X')
            param_name: The parameter name (e.g., 'RSI_OVERSOLD')
            default_value: The default value to return if not found (defaults to None)

        Returns:
            The parameter value for the symbol, the global setting, or the default value
        """
        # Try to get from symbol-specific parameters
        if symbol in self.symbol_params and param_name in self.symbol_params[symbol]:
            value = self.symbol_params[symbol][param_name]
            logger.debug("Using symbol-specific param for %s: %s=%s", symbol, param_name, value)
            return value

        # Fall back to global setting
        if hasattr(self, param_name.lower()):
            return getattr(self, param_name.lower())

        # Use property getter if direct attribute access fails
        property_name = param_name
        if hasattr(self, property_name):
            property_value = getattr(self, property_name)
            if callable(property_value):
                return property_value()
            return property_value

        # Last resort, return the provided default
        logger.warning("Parameter %s not found for %s, using default: %s", param_name, symbol, default_value)
        return default_value

    @property
    def SYMBOLS(self) -> List[str]:
        """Return symbols list."""
        return self.symbols

    @property
    def TIMEFRAME(self) -> str:
        """Return timeframe."""
        return self.timeframe

    @property
    def ACCOUNT_BALANCE(self) -> float:
        """Return account balance."""
        return self.account_balance

    @property
    def RISK_PER_TRADE(self) -> float:
        """Return risk per trade."""
        return self.risk_per_trade

    @property
    def MAX_CONCURRENT_POSITIONS(self) -> int:
        """Return max concurrent positions."""
        return self.max_concurrent_positions

    @property
    def USE_ATR_EXIT(self) -> bool:
        """Return use_atr_exit flag."""
        return self.use_atr_exit

    @property
    def ATR_PERIOD(self) -> int:
        """Return ATR period."""
        return self.atr_period

    @property
    def ATR_STOP_LOSS_MULTIPLIER(self) -> float:
        """Return ATR stop loss multiplier."""
        return self.atr_stop_loss_multiplier

    @property
    def ATR_TAKE_PROFIT_MULTIPLIER(self) -> float:
        """Return ATR take profit multiplier."""
        return self.atr_take_profit_multiplier

    @property
    def USE_ATR_TRAILING_STOP(self) -> bool:
        """Return use_atr_trailing_stop flag."""
        return self.use_atr_trailing_stop

    @property
    def ATR_TRAILING_STOP_MULTIPLIER(self) -> float:
        """Return ATR trailing stop multiplier."""
        return self.atr_trailing_stop_multiplier

    @property
    def STOP_LOSS_PCT(self) -> float:
        """Return stop loss percentage."""
        return self.stop_loss_pct

    @property
    def TAKE_PROFIT_PCT(self) -> float:
        """Return take profit percentage."""
        return self.take_profit_pct

    @property
    def MIN_RISK_REWARD_RATIO(self) -> float:
        """Return minimum risk-reward ratio."""
        return self.min_risk_reward_ratio

    @property
    def MAX_POSITION_PCT(self) -> float:
        """Return max position percentage."""
        return self.max_position_pct

    @property
    def IB_HOST(self) -> str:
        """Return IB host."""
        return self.ib_host

    @property
    def IB_PORT(self) -> int:
        """Return IB port."""
        return self.ib_port

    @property
    def IB_CLIENT_ID(self) -> int:
        """Return IB client id."""
        return self.ib_client_id

    @property
    def IB_ACCOUNT_ID(self) -> str:
        """Return IB account id."""
        return self.ib_account_id

    @property
    def RSI_PERIOD(self) -> int:
        """Return RSI period."""
        return self.rsi_period

    @property
    def RSI_OVERSOLD(self) -> int:
        """Return RSI oversold threshold."""
        return self.rsi_oversold

    @property
    def RSI_OVERBOUGHT(self) -> int:
        """Return RSI overbought threshold."""
        return self.rsi_overbought

    @property
    def SMA_SHORT(self) -> int:
        """Return short SMA period."""
        return self.sma_short

    @property
    def SMA_LONG(self) -> int:
        """Return long SMA period."""
        return self.sma_long

    @property
    def USE_MFI(self) -> bool:
        """Return use_mfi flag."""
        return self.use_mfi

    @property
    def MFI_PERIOD(self) -> int:
        """Return MFI period."""
        return self.mfi_period

    @property
    def MFI_OVERSOLD(self) -> int:
        """Return MFI oversold threshold."""
        return self.mfi_oversold

    @property
    def MFI_OVERBOUGHT(self) -> int:
        """Return MFI overbought threshold."""
        return self.mfi_overbought

    @property
    def USE_VWAP(self) -> bool:
        """Return use_vwap flag."""
        return self.use_vwap

    @property
    def VWAP_PERIOD(self) -> Union[int, str]:
        """Return VWAP period."""
        return self.vwap_period

    @property
    def VWAP_DEVIATION_PCT(self) -> float:
        """Return VWAP deviation percent."""
        return self.vwap_deviation_pct

    @property
    def USE_VOLUME_FILTER(self) -> bool:
        """Return use_volume_filter flag."""
        return self.use_volume_filter

    @property
    def VOLUME_FILTER_THRESHOLD(self) -> float:
        """Return volume filter threshold."""
        return self.volume_filter_threshold

    @property
    def VOLUME_FILTER_PERIOD(self) -> int:
        """Return volume filter period."""
        return self.volume_filter_period

    @property
    def USE_VOLATILITY_TIME_FILTER(self) -> bool:
        """Return use_volatility_time_filter flag."""
        return self.use_volatility_time_filter

    @property
    def TRADING_HOURS_START(self) -> str:
        """Return trading hours start."""
        return self.trading_hours_start

    @property
    def TRADING_HOURS_END(self) -> str:
        """Return trading hours end."""
        return self.trading_hours_end

    @property
    def AVOID_FIRST_MINUTES(self) -> int:
        """Return avoid first minutes."""
        return self.avoid_first_minutes

    @property
    def AVOID_LAST_MINUTES(self) -> int:
        """Return avoid last minutes."""
        return self.avoid_last_minutes

    @property
    def REQUIRE_MULTIPLE_SIGNALS(self) -> bool:
        """Return require_multiple_signals flag."""
        return self.require_multiple_signals

    @property
    def MINIMUM_SIGNALS_REQUIRED(self) -> int:
        """Return minimum signals required."""
        return self.minimum_signals_required

    @property
    def USE_ALPHA_VANTAGE_FOR_FOREX(self) -> bool:
        """Return use_alpha_vantage_for_forex flag."""
        return self.use_alpha_vantage_for_forex

    @property
    def ALPHA_VANTAGE_API_KEY(self) -> str:
        """Return Alpha Vantage API key."""
        return self.alpha_vantage_api_key

    @property
    def ALPHA_VANTAGE_RETRY_DELAY(self) -> int:
        """Return Alpha Vantage retry delay."""
        return self.alpha_vantage_retry_delay

    @property
    def BACKTEST_START(self) -> str:
        """Return backtest start date."""
        return self.backtest_start

    @property
    def BACKTEST_END(self) -> str:
        """Return backtest end date."""
        return self.backtest_end

    @property
    def LIVE_TRADING_POLL_INTERVAL_SECONDS(self) -> int:
        """Return live trading poll interval in seconds."""
        return self.live_trading_poll_interval_seconds

    @property
    def USE_INDICATOR_SELL_SIGNALS(self) -> bool:
        """Return use_indicator_sell_signals flag."""
        return self.use_indicator_sell_signals

    @property
    def TRADE_ONLY_REGULAR_HOURS(self) -> bool:
        """Return trade_only_regular_hours flag."""
        return self.trade_only_regular_hours

    def __post_init__(self) -> None:
        """Validate configuration after initialization."""
        if not 0 < self.risk_per_trade <= 1:
            raise ValueError("risk_per_trade must be between 0 and 1")
        if not 0 < self.max_position_pct <= 1:
            raise ValueError("max_position_pct must be between 0 and 1")
        if self.use_atr_exit:
            if self.atr_period <= 0:
                raise ValueError("atr_period must be positive")
            if self.atr_stop_loss_multiplier <= 0:
                raise ValueError("atr_stop_loss_multiplier must be positive")
            if self.atr_take_profit_multiplier <= 0:
                raise ValueError("atr_take_profit_multiplier must be positive")
            if self.use_atr_trailing_stop and self.atr_trailing_stop_multiplier <= 0:
                raise ValueError("atr_trailing_stop_multiplier must be positive")
            if self.min_risk_reward_ratio <= 0:
                raise ValueError("min_risk_reward_ratio must be positive")
        else:
            if not 0 < self.stop_loss_pct < 1:
                raise ValueError("stop_loss_pct must be between 0 and 1")
            if not 0 < self.take_profit_pct < 1:
                raise ValueError("take_profit_pct must be between 0 and 1")

        # Validate VWAP period
        if isinstance(self.vwap_period, str) and self.vwap_period not in ['D', 'W']:
            try:
                int_period = int(self.vwap_period)
                if int_period <= 0:
                    raise ValueError("vwap_period as integer must be positive")
                self.vwap_period = int_period
            except ValueError as e:
                logger.warning(
                    "Invalid vwap_period string: '%s'. "
                    "Must be 'D', 'W', or a positive integer.",
                    self.vwap_period
                )
                raise ValueError(
                    f"Invalid vwap_period string: '{self.vwap_period}'. "
                    "Must be 'D', 'W', or a positive integer."
                ) from e
        elif isinstance(self.vwap_period, int) and self.vwap_period <= 0:
            raise ValueError("vwap_period as integer must be positive")
        elif not isinstance(self.vwap_period, (str, int)):
            logger.warning(
                "vwap_period must be a string or an integer, got %s",
                type(self.vwap_period)
            )
            raise TypeError(
                f"vwap_period must be a string or an integer, got {type(self.vwap_period)}"
            )

    def print_summary(self) -> None:
        """Prints a summary of the trading configuration."""
        logger.info("Trading Configuration Summary:")
        logger.info("Symbols: %s", ", ".join(self.symbols))
        logger.info("Timeframe: %s", self.timeframe)
        logger.info("Risk per trade: %.1f%%", self.risk_per_trade * 100)
        logger.info("Max concurrent positions: %d", self.max_concurrent_positions)
        if self.use_atr_exit:
            logger.info(
                "ATR Stop Loss (Period: %d, Initial Multiplier: %.1f)",
                self.atr_period, self.atr_stop_loss_multiplier
            )
            if self.use_atr_trailing_stop:
                logger.info(
                    "ATR Trailing Stop (Multiplier: %.1f)",
                    self.atr_trailing_stop_multiplier
                )
            else:
                logger.info("ATR Trailing Stop: DISABLED")
            logger.info(
                "ATR Take Profit (Multiplier: %.1f)",
                self.atr_take_profit_multiplier
            )
            logger.info(
                "Minimum Risk-Reward Ratio: %.1f",
                self.min_risk_reward_ratio
            )
        else:
            logger.info("Fixed Stop Loss: %.1f%%", self.stop_loss_pct * 100)
            logger.info("Fixed Take Profit: %.1f%%", self.take_profit_pct * 100)
        if self.max_position_pct == 1.0:
            logger.info("Max Position Size: Uncapped (Limited by risk & cash)")
        else:
            logger.info(
                "Max Position Size: %.1f%% of portfolio",
                self.max_position_pct * 100
            )
        logger.info(
            "Indicator-based sell signals: %s",
            'ENABLED' if self.use_indicator_sell_signals else 'DISABLED'
        )
        logger.info(
            "Trade only during regular hours: %s",
            'ENABLED' if self.trade_only_regular_hours else 'DISABLED'
        )
        logger.info("\nTechnical Indicators:")
        logger.info(
            "RSI (Period: %d, Oversold: %d, Overbought: %d)",
            self.rsi_period, self.rsi_oversold, self.rsi_overbought
        )
        logger.info(
            "SMA (Short: %d, Long: %d)",
            self.sma_short, self.sma_long
        )
        logger.info(
            "MFI (Period: %d, Oversold: %d, Overbought: %d)",
            self.mfi_period, self.mfi_oversold, self.mfi_overbought
        )
        logger.info(
            "VWAP (Period: %s, Deviation: %.1f%%)",
            self.vwap_period, self.vwap_deviation_pct * 100
        )


def get_vwap_numeric_period(vwap_period_config: Union[int, str], default_period: int = 20) -> int:
    """Calculate the numeric period for VWAP based on config value.

    Args:
        vwap_period_config: The value from config (int, 'D', 'W', or numeric string).
        default_period: The default period to return if config is invalid.

    Returns:
        The calculated numeric period.
    """
    if isinstance(vwap_period_config, str):
        if vwap_period_config == 'D':
            return 390  # Approx bars in a day
        if vwap_period_config == 'W':
            return 1950  # Approx bars in a week
        try:
            numeric_period = int(vwap_period_config)
            if numeric_period > 0:
                return numeric_period
            logger.warning(
                "VWAP period string '%s' is not positive, using default %d",
                vwap_period_config, default_period
            )
            return default_period
        except ValueError:
            logger.warning(
                "Unknown VWAP period string '%s', using default %d",
                vwap_period_config, default_period
            )
            return default_period
    elif isinstance(vwap_period_config, int):
        if vwap_period_config > 0:
            return vwap_period_config
        logger.warning(
            "VWAP period integer %d is not positive, using default %d",
            vwap_period_config, default_period
        )
        return default_period
    else:
        logger.warning(
            "Invalid VWAP period type: %s, using default %d",
            type(vwap_period_config), default_period
        )
        return default_period


def load_config(config_path: str = 'config.yaml') -> TradingConfig:
    """Loads configuration from a YAML file, using defaults for missing values.

    Args:
        config_path: Path to the YAML configuration file.

    Returns:
        An instance of TradingConfig.
    """
    # Create a TradingConfig instance with default values
    # The __init__ method will handle loading from config.yaml
    config = TradingConfig()

    # Log that configuration was loaded
    if os.path.exists(config_path):
        logger.info("Loaded configuration from %s", config_path)
    else:
        logger.warning(
            "Config file %s not found. Using default configuration.",
            config_path
        )

    return config
