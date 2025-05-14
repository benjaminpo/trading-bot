#  Trading Bot for Leveraged ETFs

![License](https://img.shields.io/badge/license-GPL%203.0-blue.svg)
![Python](https://img.shields.io/badge/python-3.9%2B-green.svg)

The trading bot implements multiple technical indicators and strategies for optimal trading decisions in both live and backtesting environments.

## Overview

This trading bot analyzes market data using technical indicators such as RSI, MFI, and VWAP to generate buy/sell signals for ETFs and other financial instruments. It connects directly to Interactive Brokers for live trading and uses various data sources including Yahoo Finance for simulation and backtesting.

### Key Features

- Real-time market data analysis from multiple sources
- Comprehensive technical indicator suite (RSI, MFI, VWAP, SMA, and more)
- Advanced strategy combination framework
- Risk management with dynamic position sizing
- Customizable stop-loss and take-profit mechanisms
- Interactive Brokers API integration for live trading
- Historical data backtesting with performance analytics
- Support for multiple timeframes (1m, 5m, etc.)
- Modular, maintainable architecture
- Extensible filter system for signal validation

## Project Structure

```
day-trading-bot/
├── config.py             # Configuration settings
├── config.yaml           # YAML configuration for easier editing
├── data_handler.py       # Market data retrieval and processing
├── main.py               # Main application and trading bot logic
├── filters.py            # Signal filtering and validation
├── strategies.py         # Trading strategies implementation
├── requirements.txt      # Project dependencies
├── run.sh                # Main execution script
├── run-live.sh           # Live trading execution script
├── run-backtest.sh       # Backtesting execution script
├── run_tests.py          # Test runner script for unit tests
├── test-improvements.sh  # Testing script for strategy improvements
├── README.md             # Project documentation
├── data/                 # Historical market data files
│   └── [Symbol]_[Date_Range]_[Timeframe].csv
├── patches/              # Custom patches and extensions
├── tests/                # Unit tests for each module
│   ├── test_data_handler.py
│   ├── test_filters.py
│   ├── test_strategies.py
│   └── mock_config.py    # Mock configurations for testing
└── __pycache__/          # Python cache files
```

## Technical Indicators

The bot uses several technical indicators to generate trading signals:

1. **RSI (Relative Strength Index)**: Monitors overbought/oversold conditions
2. **MFI (Money Flow Index)**: Volume-weighted RSI for stronger signals
3. **VWAP (Volume-Weighted Average Price)**: Price action relative to average volumes
4. **SMA/EMA (Moving Averages)**: Trend direction and potential crossovers
5. **Bollinger Bands**: Volatility-based trading ranges
6. **MACD**: Trend momentum and direction changes

## Trading Strategies

The bot implements multiple trading strategies through a modular strategy pattern:

### RSI Strategy
- Buy when RSI is below oversold threshold and SMA short crosses above SMA long
- Sell when RSI exceeds overbought threshold

### MFI Strategy
- Uses overbought/oversold levels
- Detects bullish/bearish divergence
- Monitors trend confirmation signals

### VWAP Strategy
- Identifies price crossing VWAP lines
- Detects bounces off VWAP levels (support/resistance)
- Trades within VWAP bands

### Filter System
The bot implements custom filters to validate trading signals:
- Volatility filters
- Volume threshold filters
- Time-of-day filters
- Trend alignment filters

## Installation

1. Clone the repository:
```bash
git clone https://github.com/benjaminpo/trading-bot.git
cd trading-bot
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Install TA-Lib (may require additional steps based on your OS):
   - macOS: `brew install ta-lib` (requires Homebrew)
   - Linux: `apt-get install ta-lib` (Ubuntu/Debian)
   - Windows: Download and install from http://ta-lib.org/

4. (Optional) If using Interactive Brokers, ensure TWS or IB Gateway is running.

## Configuration

Edit `config.yaml` or `config.py` to customize settings:

- `SYMBOLS`: List of ETFs to trade (default: TQQQ, SQQQ, QQQ, GLD)
- `TIMEFRAME`: Trading timeframe (default: 1 minute)
- Technical indicator parameters (RSI, MFI, VWAP thresholds)
- Risk management settings (stop-loss, take-profit percentages)
- Interactive Brokers connection settings

## Usage

### Live Trading
```bash
./run-live.sh
```

The bot will attempt to connect to Interactive Brokers and begin trading based on configured strategies.

### Backtesting
```bash
./run-backtest.sh
```

## Data Management

The bot can use multiple data sources:
- Interactive Brokers for live trading
- Yahoo Finance for historical data
- Alpha Vantage as an alternative source
- Finnhub for real-time market data

Historical data is stored in CSV format in the `data/` directory, organized by symbol, date range, and timeframe.

## Testing Framework

The bot includes a comprehensive test suite to ensure code quality and functionality:

### Running Tests
```bash
python run_tests.py
```

### Test Structure
- **test_data_handler.py**: Tests for data retrieval, cleaning, and indicator calculation
- **test_filters.py**: Tests for signal filtering logic and market condition detection
- **test_strategies.py**: Tests for trading strategies and signal generation

### Test Features
- Mock configurations for isolated testing
- Data fixtures for consistent test conditions
- Patching for external dependencies
- Comprehensive test coverage for critical components

### Test-Driven Development
The project follows test-driven development practices:
1. Write tests for expected behavior
2. Implement features to pass tests
3. Refactor while maintaining test integrity

## Maintenance and Troubleshooting

### Common Issues
- **Data Source Connectivity**: If Yahoo Finance or other data sources experience issues, the bot will fall back to alternative sources automatically
- **Test Failures**: Run `python run_tests.py` to identify and fix issues before deployment
- **Configuration Errors**: Check `config.yaml` for syntax errors if the bot fails to start

### Maintenance Tasks
- Update historical data periodically with `./run-backtest.sh --update-data`
- Run the test suite after any code changes: `python run_tests.py`
- Monitor log files for warnings and errors in `trading_bot.log`

## Risk Management

The bot implements several risk management techniques:

- Dynamic position sizing based on account risk percentage
- Automatic stop-loss orders with trailing options
- Multiple take-profit targets
- Strategy diversification
- Maximum drawdown protection
- Daily loss limits
- Time-based position management

## Advanced Features

- **Multiple Timeframe Analysis**: Analyzing multiple timeframes simultaneously
- **Sentiment Analysis**: Optional integration with news sentiment
- **Performance Tracking**: Detailed statistics on strategy performance
- **Volatility Adjustment**: Adapting to changing market conditions
- **Custom Alerts**: Email or webhook notifications for significant events

## Requirements

Key dependencies:
- pandas, numpy (data analysis)
- yfinance, alpha_vantage, finnhub (market data)
- TA-Lib, ta (technical analysis indicators)
- ib_insync (Interactive Brokers API)
- backtrader, vectorbt (backtesting frameworks)
- matplotlib, seaborn, plotly (visualization)
- pandas_market_calendars (market calendar awareness)
- loguru (advanced logging)

See `requirements.txt` for the full list of dependencies.

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Disclaimer

This software is for educational purposes only. Trading financial instruments carries risk. Past performance is not indicative of future results. Use at your own risk.
