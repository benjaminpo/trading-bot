"""
TQQQ/SQQQ Day Trading Bot

This module implements a trading bot for ETFs with focus on TQQQ and SQQQ,
using technical indicators like RSI, MFI and VWAP for generating trading signals.
It can connect to Interactive Brokers for live trading or fall back to yfinance data.
"""

import asyncio
import logging
import sys
import argparse
from datetime import datetime, time as dt_time
from dataclasses import dataclass, field
from typing import Dict, Optional, List

import backtrader as bt
from ib_insync import IB, Stock, Forex, Order

from config import TradingConfig
from data_handler import DataHandler
from strategies import StrategyManager

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('trading_bot.log'),
        logging.StreamHandler(sys.stdout)
    ],
    force=True
)
logger = logging.getLogger(__name__)


@dataclass
class TradingState:
    """Holds trading state to reduce number of class attributes."""
    positions: Dict[str, float] = field(default_factory=dict)
    account_balance: float = 0.0
    entry_prices: Dict[str, float] = field(default_factory=dict)
    stop_losses: Dict[str, float] = field(default_factory=dict)
    take_profits: Dict[str, float] = field(default_factory=dict)


class TradingBot:
    """Production-grade day trading bot for ETFs."""

    def __init__(self, use_ib: bool = True) -> None:
        """Initialize the trading bot.

        Args:
            use_ib (bool): Whether to use Interactive Brokers
        """
        self.config = TradingConfig()
        self.ib = None
        self.use_ib = use_ib

        self.state = TradingState(
            positions={symbol: 0 for symbol in self.config.SYMBOLS},
            account_balance=self.config.ACCOUNT_BALANCE
        )

        self.data_handler = DataHandler(self.config)
        self.strategy_manager = StrategyManager(self.config)

        self.min_bars_needed = self._calculate_min_bars()

    def _calculate_min_bars(self) -> int:
        """Calculate the minimum number of bars required for indicators."""
        periods = [
            self.config.RSI_PERIOD + 1,
            self.config.SMA_LONG,
            self.config.ATR_PERIOD + 1,
        ]
        if self.config.USE_MFI:
            periods.append(self.config.MFI_PERIOD + 1)
        if isinstance(self.config.VWAP_PERIOD, int):
            periods.append(self.config.VWAP_PERIOD)

        return max(periods) if periods else 20

    async def connect_ib(self) -> bool:
        """Connect to Interactive Brokers.

        Returns:
            bool: True if connection successful, False otherwise
        """
        try:
            self.ib = IB()
            await self.ib.connectAsync(
                self.config.IB_HOST,
                self.config.IB_PORT,
                clientId=self.config.IB_CLIENT_ID,
                timeout=15
            )
            logger.info("Connected to Interactive Brokers")
            return True
        except asyncio.TimeoutError as e:
            logger.error("Timeout connecting to IB: %s", e)
            self.use_ib = False
            return False
        except (ValueError, KeyError, TypeError, ConnectionRefusedError) as e:
            logger.error("Failed to connect to IB: %s", e)
            self.use_ib = False
            return False
        except Exception as e:
            logger.exception("Unexpected error connecting to IB: %s", e)
            self.use_ib = False
            raise

    def _calculate_position_size(self, symbol: str, price: float) -> int:
        """Calculate position size based on risk management rules, account size,
        and recent performance.

        Args:
            symbol: Trading symbol
            price: Current price for the symbol

        Returns:
            int: Number of shares to trade
        """
        if price <= 0:
            logger.warning("Invalid price %.2f for %s. Cannot calculate position size.", price, symbol)
            return 0

        # Get base allocation from config
        base_allocation = self.config.POSITION_SIZE_PCT

        # Get account value (in a real system, this would come from the broker API)
        account_value = self.state.account_balance

        # Calculate baseline position value based on account size
        position_value = account_value * base_allocation

        # Adjust based on market conditions
        if hasattr(self, '_market_conditions') and symbol in self._market_conditions:
            conditions = self._market_conditions[symbol]

            # Reduce size in highly volatile markets
            if conditions.get('is_volatile', False):
                volatility_penalty = min(conditions.get('volatility', 0) * 20, 0.4)  # Cap at 40% reduction
                position_value *= (1 - volatility_penalty)
                logger.debug("%s: Reduced position by %.1f%% due to high volatility",
                           symbol, volatility_penalty * 100)

            # Increase size slightly in strong trends
            if conditions.get('is_trending', False):
                trend_strength = conditions.get('trend_strength', 0)
                trend_direction = conditions.get('trend_direction', '')

                if trend_direction == 'up':
                    trend_bonus = min(trend_strength * 10, 0.3)  # Cap at 30% increase
                    position_value *= (1 + trend_bonus)
                    logger.debug("%s: Increased position by %.1f%% due to strong uptrend",
                               symbol, trend_bonus * 100)

        # Adjust based on win rate
        win_rate = self._get_recent_win_rate(symbol)
        if win_rate is not None:
            # Adjust position sizing based on recent performance
            if win_rate > 0.6:  # Above 60% win rate
                win_rate_bonus = min((win_rate - 0.6) * 2, 0.2)  # Cap at 20% increase
                position_value *= (1 + win_rate_bonus)
                logger.debug("%s: Increased position by %.1f%% due to high win rate (%.1f%%)",
                           symbol, win_rate_bonus * 100, win_rate * 100)
            elif win_rate < 0.4:  # Below 40% win rate
                win_rate_penalty = min((0.4 - win_rate) * 2, 0.3)  # Cap at 30% decrease
                position_value *= (1 - win_rate_penalty)
                logger.debug("%s: Reduced position by %.1f%% due to low win rate (%.1f%%)",
                           symbol, win_rate_penalty * 100, win_rate * 100)

        # Don't exceed maximum position size per symbol
        max_position_pct = self.config.MAX_POSITION_PCT
        if position_value > account_value * max_position_pct:
            position_value = account_value * max_position_pct
            logger.debug("%s: Capping position at maximum allocation (%.1f%%)",
                       symbol, max_position_pct * 100)

        # Calculate shares based on current price
        shares = int(position_value / price)

        # Apply minimum and maximum share constraints
        min_shares = self.config.MIN_SHARES_PER_TRADE
        max_shares = self.config.MAX_SHARES_PER_TRADE

        if shares < min_shares:
            logger.debug("%s: Adjusting position to minimum share count (%d)", symbol, min_shares)
            shares = min_shares

        if shares > max_shares:
            logger.debug("%s: Adjusting position to maximum share count (%d)", symbol, max_shares)
            shares = max_shares

        # Check if remaining buying power is sufficient
        estimated_cost = shares * price
        if estimated_cost > self.state.account_balance:
            # Scale down to available buying power
            shares = int(self.state.account_balance / price)
            logger.debug("%s: Scaling down position to %d shares due to buying power constraint",
                       symbol, shares)

        logger.info("%s: Calculated position size: %d shares (%.1f%% allocation, $%.2f)",
                   symbol, shares, (shares * price / account_value) * 100, shares * price)

        return shares

    async def _handle_buy_signal(self, symbol: str, price: float, stop_loss: float, take_profit: float, signal_sources: List[str]) -> bool:
        """Handle buy signal by placing order and updating state.

        Args:
            symbol: Trading symbol
            price: Current price
            stop_loss: Stop loss price level
            take_profit: Take profit price level
            signal_sources: List of strategy names that generated buy signals

        Returns:
            bool: Whether buy was successful
        """
        # Calculate position size using our adaptive sizing logic
        position_size = self._calculate_position_size(symbol, price)
        if position_size <= 0:
            logger.warning("%s: Calculated position size is zero or negative. Skipping buy.", symbol)
            return False

        # Place buy order - in production this would connect to broker API
        if self.use_ib and self.ib and self.ib.isConnected():
            try:
                # Create contract
                contract = None
                if "=" in symbol:  # Forex pair
                    base_ccy = symbol.split('=')[0][:3]
                    quote_ccy = symbol.split('=')[0][3:]
                    contract = Forex(base_ccy, quote_ccy)
                else:  # Stock/ETF
                    contract = Stock(symbol, 'SMART', 'USD')

                # Create order
                order = Order()
                order.action = 'BUY'
                order.orderType = 'MARKET'
                order.totalQuantity = position_size

                # Place order
                trade = self.ib.placeOrder(contract, order)
                logger.info("%s: Placed buy order via IB for %d shares", symbol, position_size)

                # Wait for order to complete
                for _ in range(10):  # Try for 10 seconds
                    if trade.orderStatus.status == 'Filled':
                        fill_price = trade.orderStatus.avgFillPrice
                        logger.info("%s: Buy order filled at %.2f", symbol, fill_price)
                        price = fill_price  # Use actual fill price
                        break
                    await asyncio.sleep(1)

                if trade.orderStatus.status != 'Filled':
                    logger.warning("%s: Buy order not filled within timeout. Status: %s",
                                 symbol, trade.orderStatus.status)
                    return False
            except Exception as e:
                logger.error("%s: Error placing IB buy order: %s", symbol, e)
                return False
        else:
            # Simulation mode
            logger.info("%s: Buy signal triggered at %.2f (%d shares)", symbol, price, position_size)

        # Update position state
        self.state.positions[symbol] = position_size
        self.state.entry_prices[symbol] = price
        self.state.stop_losses[symbol] = stop_loss
        self.state.take_profits[symbol] = take_profit

        # Record this trade in history
        if not hasattr(self, 'trade_history'):
            self.trade_history = {}

        if symbol not in self.trade_history:
            self.trade_history[symbol] = []

        # Create trade record
        trade_record = {
            'action': 'BUY',
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'price': price,
            'size': position_size,
            'signals': signal_sources,
            'stop_loss': stop_loss,
            'take_profit': take_profit,
            'value': price * position_size
        }

        self.trade_history[symbol].append(trade_record)

        # Update account stats
        self.state.account_balance -= price * position_size

        logger.info("%s: Bought %d shares @ %.2f. SL: %.2f, TP: %.2f",
                   symbol, position_size, price, stop_loss, take_profit)

        return True

    async def _handle_sell_signal(self, symbol: str, price: float, signal_sources: List[str], reason: str = "Signal") -> bool:
        """Handle sell signal by placing order and updating state.

        Args:
            symbol: Trading symbol
            price: Current price
            signal_sources: List of strategy names that generated sell signals
            reason: Reason for selling (Signal, Stop Loss, Take Profit)

        Returns:
            bool: Whether sell was successful
        """
        # Check if we have a position
        position_size = self.state.positions.get(symbol, 0)
        if position_size <= 0:
            logger.debug("%s: No position to sell", symbol)
            return False

        entry_price = self.state.entry_prices.get(symbol, 0)

        # Place sell order - in production this would connect to broker API
        if self.use_ib and self.ib and self.ib.isConnected():
            try:
                # Create contract
                contract = None
                if "=" in symbol:  # Forex pair
                    base_ccy = symbol.split('=')[0][:3]
                    quote_ccy = symbol.split('=')[0][3:]
                    contract = Forex(base_ccy, quote_ccy)
                else:  # Stock/ETF
                    contract = Stock(symbol, 'SMART', 'USD')

                # Create order
                order = Order()
                order.action = 'SELL'
                order.orderType = 'MARKET'
                order.totalQuantity = position_size

                # Place order
                trade = self.ib.placeOrder(contract, order)
                logger.info("%s: Placed sell order via IB for %d shares", symbol, position_size)

                # Wait for order to complete
                for _ in range(10):  # Try for 10 seconds
                    if trade.orderStatus.status == 'Filled':
                        fill_price = trade.orderStatus.avgFillPrice
                        logger.info("%s: Sell order filled at %.2f", symbol, fill_price)
                        price = fill_price  # Use actual fill price
                        break
                    await asyncio.sleep(1)

                if trade.orderStatus.status != 'Filled':
                    logger.warning("%s: Sell order not filled within timeout. Status: %s",
                                 symbol, trade.orderStatus.status)
                    return False
            except Exception as e:
                logger.error("%s: Error placing IB sell order: %s", symbol, e)
                return False
        else:
            # Simulation mode
            logger.info("%s: Sell signal triggered at %.2f (%d shares)", symbol, price, position_size)

        # Calculate profit/loss
        profit = 0
        profit_pct = 0
        if entry_price > 0:
            profit = (price - entry_price) * position_size
            profit_pct = ((price / entry_price) - 1) * 100
            logger.info("%s: P&L: $%.2f (%.2f%%)", symbol, profit, profit_pct)

        # Record this trade in history
        if not hasattr(self, 'trade_history'):
            self.trade_history = {}

        if symbol not in self.trade_history:
            self.trade_history[symbol] = []

        # Create trade record
        trade_record = {
            'action': 'SELL',
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'price': price,
            'size': position_size,
            'signals': signal_sources,
            'reason': reason,
            'profit': profit,
            'profit_pct': profit_pct,
            'value': price * position_size
        }

        self.trade_history[symbol].append(trade_record)

        # Update account state
        self.state.account_balance += price * position_size

        # Clear position data
        self.state.positions[symbol] = 0
        self.state.entry_prices[symbol] = 0
        self.state.stop_losses[symbol] = 0
        self.state.take_profits[symbol] = 0

        logger.info("%s: Sold %d shares @ %.2f. Reason: %s",
                   symbol, position_size, price, reason)

        return True

    def _get_recent_win_rate(self, symbol: str, lookback_trades: int = 10) -> Optional[float]:
        """Calculate the win rate for recent trades of a symbol.

        Args:
            symbol: The trading symbol to check
            lookback_trades: Number of recent trades to consider

        Returns:
            float: Win rate as decimal (0.0 to 1.0) or None if not enough data
        """
        if not hasattr(self, 'trade_history'):
            self.trade_history = {}
            return None

        if symbol not in self.trade_history:
            return None

        # Get recent trades for this symbol
        symbol_trades = self.trade_history[symbol]

        # If we don't have enough trades, return None
        if len(symbol_trades) < 3:  # Need at least 3 trades for meaningful stats
            return None

        # Get at most the last N trades
        recent_trades = symbol_trades[-lookback_trades:] if len(symbol_trades) > lookback_trades else symbol_trades

        # Count profitable trades
        profitable_trades = sum(1 for trade in recent_trades if trade.get('profit_pct', 0) > 0)

        # Calculate win rate
        win_rate = profitable_trades / len(recent_trades)

        logger.debug("%s: Recent win rate: %.1f%% (%d/%d profitable trades)",
                   symbol, win_rate * 100, profitable_trades, len(recent_trades))

        return win_rate


class MFIIndicator(bt.Indicator):
    """Custom Money Flow Index Indicator Implementation for Backtrader"""

    lines = ('mfi',)
    params = (('period', 14),)

    def __init__(self):
        # Typical price (high + low + close)/3
        typical_price = (self.data.high + self.data.low + self.data.close) / 3.0

        # Money flow (typical price * volume)
        money_flow = typical_price * self.data.volume

        # Calculate price diff with 1-bar lookback
        price_diff = typical_price - typical_price(-1)

        # Positive and negative money flow separation
        # Use more efficient Backtrader operations with If condition
        positive_flow = bt.If(price_diff > 0, money_flow, 0.0)
        negative_flow = bt.If(price_diff < 0, money_flow, 0.0)

        # Sum positive and negative money flow over the specified period
        pos_flow_sum = bt.indicators.SumN(positive_flow, period=self.p.period)
        neg_flow_sum = bt.indicators.SumN(negative_flow, period=self.p.period)

        # Add a small epsilon to both positive and negative flow sum to avoid division by zero
        # and handle edge cases where one or both might be near zero
        epsilon = 1e-10  # Very small number

        # Calculate money ratio with improved safe division
        # Add epsilon to both numerator and denominator to avoid extreme values
        money_ratio = (pos_flow_sum + epsilon) / (neg_flow_sum + epsilon)

        # MFI calculation: 100 - (100 / (1 + money ratio))
        # Ensure MFI stays within 0-100 range using bt.Max and bt.Min
        raw_mfi = 100.0 - (100.0 / (1.0 + money_ratio))
        self.lines.mfi = bt.Max(0.0, bt.Min(100.0, raw_mfi))


class BacktestStrategy(bt.Strategy):
    """Strategy used for backtesting."""

    params = {
        # Default parameter values
        'rsi_period': 14,
        'sma_short': 20,
        'sma_long': 50,
        'rsi_oversold': 30,
        'rsi_overbought': 70,
        'mfi_period': 14,
        'mfi_oversold': 20,
        'mfi_overbought': 80,
        'USE_MFI': True,
        'USE_VWAP': True,
        'vwap_period': 'D',
        'vwap_deviation': 0.01,
        'risk_per_trade': 0.01,
        'atr_period': 14,
        'atr_multiplier': 4.0,  # Increased to reduce premature stop-outs
        'take_profit_atr_multiplier': 4.0,  # Increased for better risk/reward
        'use_atr_trailing_stop': True,
        'atr_trailing_stop_multiplier': 2.5,  # Start tightening earlier to lock in profits
        'max_position_pct': 0.2,
        'use_indicator_sell_signals': True,
    }

    def __init__(self):
        """Initialize indicators and variables."""
        # Initialize technical indicators
        self.rsi = bt.indicators.RelativeStrengthIndex(
            self.data.close, period=self.p.rsi_period
        )
        self.sma_short = bt.indicators.SimpleMovingAverage(
            self.data.close, period=self.p.sma_short
        )
        self.sma_long = bt.indicators.SimpleMovingAverage(
            self.data.close, period=self.p.sma_long
        )
        self.atr = bt.indicators.AverageTrueRange(
            self.data, period=self.p.atr_period
        )

        # Custom MFI indicator if enabled
        if self.p.USE_MFI:
            self.mfi = MFIIndicator(period=self.p.mfi_period)

        # Position tracking
        self.order = None
        self.buy_price = 0
        self.stop_loss = 0
        self.take_profit = 0

        # For tracking highest price since entry (for trailing stop)
        self.highest_price_since_entry = 0

        # Track market conditions
        self.is_trending = False
        self.trend_direction = ""
        self.is_volatile = False

        # Enhanced price pattern tracking
        self.consecutive_up_bars = 0
        self.consecutive_down_bars = 0

        # Volume analysis
        self.volume_increasing = False
        self.high_volume = False

        # Add counter for bars in trade
        self.bars_in_trade = 0

        # Volume moving average
        self.volume_ma = bt.indicators.SimpleMovingAverage(
            self.data.volume, period=20
        )

        # Add a trade log for tracking trades
        self.trade_log = []

    def next(self):
        """Main strategy logic executed on each bar."""
        # Skip if an order is pending
        if self.order:
            return

        # Current position size
        size = self.getposition(self.data).size

        # Update market condition analysis
        self._analyze_market_conditions()

        # Update price pattern analysis
        self._analyze_price_patterns()

        # Update volume analysis
        self._analyze_volume()

        # If we have no position, look for buy signals
        if not size:
            self.bars_in_trade = 0
            self._check_buy_signals()
        # If we have a position, manage it (trailing stop, take profit, etc.)
        else:
            self.bars_in_trade += 1
            self._manage_position()

    def _analyze_market_conditions(self):
        """Analyze current market conditions to guide decision making."""
        # Basic trend detection using moving averages
        if len(self) > self.p.sma_long:
            # Determine trend direction
            self.is_trending = abs(self.sma_short[0] - self.sma_long[0]) / self.sma_long[0] > 0.01

            if self.sma_short[0] > self.sma_long[0]:
                self.trend_direction = "up"
            else:
                self.trend_direction = "down"

            # Determine volatility using ATR
            if self.data.close[0] > 0:
                self.is_volatile = self.atr[0] / self.data.close[0] > 0.015  # 1.5% ATR relative to price

    def _analyze_price_patterns(self):
        """Analyze recent price patterns for confirmation signals."""
        # Reset counters if direction changes
        if len(self) > 1:
            if self.data.close[0] > self.data.close[-1]:
                self.consecutive_up_bars += 1
                self.consecutive_down_bars = 0
            elif self.data.close[0] < self.data.close[-1]:
                self.consecutive_down_bars += 1
                self.consecutive_up_bars = 0
            else:
                # Price unchanged, maintain previous counts
                pass

    def _analyze_volume(self):
        """Analyze volume for confirmation signals."""
        if len(self) > 20:
            # Check if current volume is above average
            avg_volume = self.volume_ma[0]

            if avg_volume > 0:
                volume_ratio = self.data.volume[0] / avg_volume
                self.volume_increasing = self.data.volume[0] > self.data.volume[-1] * 1.1
                self.high_volume = volume_ratio > 1.3

    def _check_buy_signals(self):
        """Check for buy signals."""
        # Skip during high volatility unless we have strong confirmation
        if self.is_volatile and not self.high_volume:
            return

        # RSI oversold condition (more aggressive in uptrends)
        rsi_threshold = self.p.rsi_oversold
        if self.trend_direction == "up":
            rsi_threshold += 5  # Less strict in uptrends

        rsi_buy = self.rsi < rsi_threshold

        # MFI oversold condition if enabled (more aggressive in uptrends)
        mfi_buy = False
        if self.p.USE_MFI:
            mfi_threshold = self.p.mfi_oversold
            if self.trend_direction == "up":
                mfi_threshold += 5  # Less strict in uptrends

            mfi_buy = self.mfi < mfi_threshold

        # Price above long-term SMA (uptrend)
        uptrend = self.data.close[0] > self.sma_long[0]

        # Strong momentum - 3 or more consecutive up bars
        strong_momentum = self.consecutive_up_bars >= 3

        # Volume confirmation - higher volume on up bars
        volume_confirms = self.volume_increasing and self.data.close[0] > self.data.open[0]

        # Combined buy signal - require either RSI or MFI to be oversold
        base_buy_signal = (rsi_buy or mfi_buy)

        # In uptrends, we can be more lenient with entries
        if self.trend_direction == "up":
            buy_signal = base_buy_signal and (uptrend or strong_momentum)
        else:
            # In downtrends or sideways markets, require stronger confirmation
            buy_signal = base_buy_signal and uptrend and (strong_momentum or volume_confirms)

        if buy_signal:
            # Calculate position size based on risk
            price = self.data.close[0]

            # Adjust ATR multiplier based on volatility and trend
            atr_multiplier = self.p.atr_multiplier
            if self.is_volatile:
                atr_multiplier *= 1.2  # Wider stops in volatile conditions
            if self.trend_direction == "up" and strong_momentum:
                atr_multiplier *= 0.9  # Tighter stops in strong uptrends

            stop_loss = price - (self.atr[0] * atr_multiplier)
            risk_per_share = price - stop_loss

            if risk_per_share <= 0:
                return

            # Calculate shares based on risk per trade
            account_value = self.broker.getvalue()
            risk_amount = account_value * self.p.risk_per_trade
            shares = int(risk_amount / risk_per_share)

            # Limit position size to max percentage
            max_position_value = account_value * self.p.max_position_pct
            max_shares = int(max_position_value / price)
            shares = min(shares, max_shares)

            if shares <= 0:
                return

            # Adjust take profit multiplier based on trend strength
            tp_multiplier = self.p.take_profit_atr_multiplier
            if self.trend_direction == "up" and strong_momentum:
                tp_multiplier *= 1.2  # Higher targets in strong uptrends

            # Calculate take profit
            take_profit = price + (self.atr[0] * tp_multiplier)

            # Get current symbol name
            symbol = self.data._name if hasattr(self.data, '_name') else 'Unknown'

            # Submit the buy order
            self.order = self.buy(size=shares)
            self.buy_price = price
            self.stop_loss = stop_loss
            self.take_profit = take_profit
            self.highest_price_since_entry = price

            # Log trade
            self.log("BUY signal at %.2f, %d shares" % (price, shares))
            self.log("Stop loss: %.2f, Take profit: %.2f" % (stop_loss, take_profit))

            # Add to trade log
            trade_entry = {
                'symbol': symbol,
                'action': 'BUY',
                'entry_date': self.data.datetime.date(0).isoformat(),
                'entry_price': price,
                'stop_loss': stop_loss,
                'take_profit': take_profit,
                'size': shares,
            }
            self.trade_log.append(trade_entry)

    def _manage_position(self):
        """Manage existing position with trailing stops and take profits."""
        # Current values
        current_price = self.data.close[0]
        current_position = self.getposition(self.data)
        symbol = self.data._name if hasattr(self.data, '_name') else 'Unknown'

        # Update highest price since entry for trailing stop
        if current_price > self.highest_price_since_entry:
            self.highest_price_since_entry = current_price

        # Check for stop loss hit
        if current_price <= self.stop_loss:
            self.log("Stop loss triggered at %.2f" % current_price)
            # Complete the trade log entry for this position
            for trade in reversed(self.trade_log):
                if trade.get('symbol') == symbol and trade.get('action') == 'BUY' and 'exit_price' not in trade:
                    trade['exit_price'] = current_price
                    trade['exit_date'] = self.data.datetime.date(0).isoformat()
                    trade['reason'] = 'Stop Loss'
                    trade['pnl'] = (current_price - trade['entry_price']) * trade['size']
                    trade['pnl_pct'] = ((current_price / trade['entry_price']) - 1) * 100
                    trade['is_win'] = False
                    break
            self.order = self.sell(size=current_position.size)
            return

        # Check for take profit hit
        if current_price >= self.take_profit:
            self.log("Take profit triggered at %.2f" % current_price)
            # Complete the trade log entry for this position
            for trade in reversed(self.trade_log):
                if trade.get('symbol') == symbol and trade.get('action') == 'BUY' and 'exit_price' not in trade:
                    trade['exit_price'] = current_price
                    trade['exit_date'] = self.data.datetime.date(0).isoformat()
                    trade['reason'] = 'Take Profit'
                    trade['pnl'] = (current_price - trade['entry_price']) * trade['size']
                    trade['pnl_pct'] = ((current_price / trade['entry_price']) - 1) * 100
                    trade['is_win'] = True
                    break
            self.order = self.sell(size=current_position.size)
            return

        # Update trailing stop if enabled - prioritize this over indicator exits
        if self.p.use_atr_trailing_stop:
            # Base ATR multiplier
            trail_multiplier = self.p.atr_trailing_stop_multiplier

            # Calculate profit percentage so far
            profit_pct = (current_price - self.buy_price) / self.buy_price

            # Time-based trailing stop adjustments - more gradual timing
            if self.bars_in_trade > 20:  # Increased from 15 to 20 bars
                trail_multiplier *= 0.92  # Increased from 0.9 to 0.92 for more gradual tightening
            if self.bars_in_trade > 40:  # Increased from 30 to 40 bars
                trail_multiplier *= 0.92  # Increased from 0.9 to 0.92
            if self.bars_in_trade > 80:  # Increased from 60 to 80 bars
                trail_multiplier *= 0.92  # Increased from 0.9 to 0.92

            # Profit-based trailing stop adjustments - more gradual
            if profit_pct > 0.018:  # Increased from 0.015 to 0.018 profit
                trail_multiplier *= 0.88  # Changed from 0.85 to 0.88 (less aggressive)
            if profit_pct > 0.035:  # Increased from 0.03 to 0.035 profit
                trail_multiplier *= 0.88  # Changed from 0.85 to 0.88 (less aggressive)
            if profit_pct > 0.06:  # Increased from 0.05 to 0.06 profit
                trail_multiplier *= 0.85  # Changed from 0.8 to 0.85 for significant profits

            # Factor in market conditions
            if self.is_volatile:
                # In volatile markets, only tighten when we have more profit
                if profit_pct > 0.015:  # Increased from 0.01 to 0.015 profit
                    trail_multiplier *= 0.92  # Less aggressive (was 0.9)

            # In strong uptrends, be more lenient
            if self.trend_direction == "up" and self.is_trending and not self.is_volatile:
                trail_multiplier *= 1.15  # Reduced from 1.2 to 1.15 to not be too lenient

            # If we have high volume and bearish momentum, still tighten stops but more gradually
            if self.high_volume and self.consecutive_down_bars >= 3:  # Keep at 3 consecutive down bars
                trail_multiplier *= 0.88  # Less aggressive (was 0.85)

            # Calculate new potential trailing stop
            new_stop = self.highest_price_since_entry - (self.atr[0] * trail_multiplier)

            # Only raise the stop loss, never lower it
            if new_stop > self.stop_loss:
                self.log("Trailing stop updated: %.2f -> %.2f" % (self.stop_loss, new_stop))
                self.stop_loss = new_stop

        # Check indicator-based sell signals if enabled
        if self.p.use_indicator_sell_signals:
            # Keep strict exit criteria
            rsi_sell = self.rsi > self.p.rsi_overbought + 10  # Keep at +10 points

            mfi_sell = False
            if self.p.USE_MFI:
                mfi_sell = self.mfi > self.p.mfi_overbought + 10  # Keep at +10 points

            # Price below short-term SMA could indicate trend change
            downtrend_signal = self.data.close[0] < self.sma_short[0]

            # Strong momentum shift - keep at 5+ consecutive down bars
            bearish_momentum = self.consecutive_down_bars >= 5

            # Volume confirmation for exit - high volume on down bars
            volume_exit_confirms = self.high_volume and self.data.close[0] < self.data.open[0]

            # Combined sell signal - require multiple confirmations
            sell_signal = (rsi_sell or mfi_sell) and downtrend_signal and (bearish_momentum or volume_exit_confirms)

            # Always consider how much profit we have
            profit_pct = (current_price - self.buy_price) / self.buy_price

            # If we've been in trade a long time with minimal profit, exit more easily
            if self.bars_in_trade > 90 and profit_pct < 0.01:  # Increased from 70 bars to 90 bars
                sell_signal = sell_signal or (downtrend_signal and self.consecutive_down_bars >= 4 and volume_exit_confirms)

            # If we have substantial profit, protect it
            if profit_pct > 0.06:  # Increased from 0.05 to 0.06 profit
                sell_signal = sell_signal or (downtrend_signal and self.consecutive_down_bars >= 3 and self.high_volume)

            if sell_signal:
                self.log("Sell signal from indicators at %.2f" % current_price)
                # Complete the trade log entry for this position
                for trade in reversed(self.trade_log):
                    if trade.get('symbol') == symbol and trade.get('action') == 'BUY' and 'exit_price' not in trade:
                        trade['exit_price'] = current_price
                        trade['exit_date'] = self.data.datetime.date(0).isoformat()
                        trade['reason'] = 'Indicator Sell'
                        trade['pnl'] = (current_price - trade['entry_price']) * trade['size']
                        trade['pnl_pct'] = ((current_price / trade['entry_price']) - 1) * 100
                        trade['is_win'] = trade['pnl'] > 0
                        break
                self.order = self.sell(size=current_position.size)
                return

    def notify_order(self, order):
        """Handle order status changes."""
        if order.status in [order.Completed]:
            if order.isbuy():
                self.log("BUY executed at %.2f" % order.executed.price)
            else:
                # Calculate profit/loss
                profit = order.executed.price - self.buy_price
                profit_pct = (profit / self.buy_price) * 100
                self.log("SELL executed at %.2f" % order.executed.price)
                self.log("P&L: $%.2f (%.2f%%)" % (profit, profit_pct))

                # Reset position trackers
                self.buy_price = 0
                self.stop_loss = 0
                self.take_profit = 0
                self.highest_price_since_entry = 0
                self.bars_in_trade = 0

            self.order = None

    def log(self, txt, dt=None):
        """Log message for debugging."""
        dt = dt or self.data.datetime.date(0)
        symbol = self.data._name if hasattr(self.data, '_name') else ''
        logger.info("%s: %s", symbol, txt)


class Backtester:
    """Handles backtesting functionality."""

    def __init__(self, config: TradingConfig) -> None:
        """Initialize backtester with configuration.

        Args:
            config (TradingConfig): Trading configuration
        """
        self.config = config
        self.data_handler = DataHandler(config)
        self.results = None
        self.cerebro = None

    def run(self) -> Optional[List]:
        """Run backtest with configured parameters.

        Returns:
            Optional[List]: Backtest results or None if failed
        """
        try:
            self.cerebro = bt.Cerebro()

            # Configure strategy parameters using config
            strategy_params = {
                'rsi_period': self.config.RSI_PERIOD,
                'sma_short': self.config.SMA_SHORT,
                'sma_long': self.config.SMA_LONG,
                'rsi_oversold': self.config.RSI_OVERSOLD,
                'rsi_overbought': self.config.RSI_OVERBOUGHT,
                'mfi_period': self.config.MFI_PERIOD,
                'mfi_oversold': self.config.MFI_OVERSOLD,
                'mfi_overbought': self.config.MFI_OVERBOUGHT,
                'USE_MFI': self.config.USE_MFI,
                'USE_VWAP': self.config.USE_VWAP,
                'vwap_period': self.config.VWAP_PERIOD,
                'vwap_deviation': self.config.VWAP_DEVIATION_PCT,
                'risk_per_trade': self.config.RISK_PER_TRADE,
                'atr_period': self.config.ATR_PERIOD,
                'atr_multiplier': self.config.ATR_STOP_LOSS_MULTIPLIER,
                'take_profit_atr_multiplier': self.config.ATR_TAKE_PROFIT_MULTIPLIER,
                'use_atr_trailing_stop': self.config.USE_ATR_TRAILING_STOP,
                'atr_trailing_stop_multiplier': self.config.ATR_TRAILING_STOP_MULTIPLIER,
                'max_position_pct': self.config.MAX_POSITION_PCT,
                'use_indicator_sell_signals': self.config.USE_INDICATOR_SELL_SIGNALS,
            }

            # Add BacktestStrategy to cerebro with our parameters
            self.cerebro.addstrategy(BacktestStrategy, **strategy_params)

            # Set starting cash
            self.cerebro.broker.setcash(self.config.ACCOUNT_BALANCE)

            # Add commission model to simulate broker fees
            self.cerebro.broker.setcommission(commission=0.0005)  # 0.05% per trade

            # Add analyzers for performance metrics
            self.cerebro.addanalyzer(bt.analyzers.SharpeRatio, _name='sharpe')
            self.cerebro.addanalyzer(bt.analyzers.DrawDown, _name='drawdown')
            self.cerebro.addanalyzer(bt.analyzers.TradeAnalyzer, _name='trades')

            # Load historical data for each symbol
            for symbol in self.config.SYMBOLS:
                logger.info("Loading historical data for %s", symbol)

                # Convert string dates to date objects
                from datetime import datetime
                start_date = datetime.strptime(self.config.BACKTEST_START, '%Y-%m-%d').date()
                end_date = datetime.strptime(self.config.BACKTEST_END, '%Y-%m-%d').date()

                # Load data from DataHandler
                df = self.data_handler.load_backtest_data(symbol, start_date, end_date)

                if df is not None and not df.empty:
                    # Prepare DataFrame for backtrader
                    df = df.rename(columns={
                        'Open': 'open', 'High': 'high', 'Low': 'low',
                        'Close': 'close', 'Volume': 'volume'
                    })

                    # Convert to backtrader data feed
                    data = bt.feeds.PandasData(
                        dataname=df,
                        datetime=None,  # Use index as datetime
                        open='open',
                        high='high',
                        low='low',
                        close='close',
                        volume='volume',
                        openinterest=-1  # No open interest data
                    )

                    # Name the data for strategy reference
                    data._name = symbol

                    # Add the data feed to cerebro
                    self.cerebro.adddata(data)
                    logger.info("Added %s to backtest with %d bars of data", symbol, len(df))
                else:
                    logger.warning("No data available for %s, skipping", symbol)

            # Run the backtest
            logger.info("Starting backtest...")
            self.results = self.cerebro.run()

            if self.results:
                logger.info("Backtest completed successfully")
                self._log_results()
                return self.results
            else:
                logger.error("Backtest failed to produce results")
                return None

        except Exception as e:
            logger.exception("Backtest failed with error: %s", e)
            return None

    def _log_results(self) -> None:
        """Log the backtest results."""
        if not self.results:
            logger.warning("No results to log")
            return

        strat = self.results[0]

        # Get final portfolio value
        portfolio_value = self.cerebro.broker.getvalue()
        profit = portfolio_value - self.config.ACCOUNT_BALANCE
        profit_pct = (profit / self.config.ACCOUNT_BALANCE) * 100

        logger.info("Backtest Results:")
        logger.info("Initial Portfolio Value: $%.2f", self.config.ACCOUNT_BALANCE)
        logger.info("Final Portfolio Value: $%.2f", portfolio_value)
        logger.info("Net Profit: $%.2f (%.2f%%)", profit, profit_pct)

        # Trade analysis
        trade_analyzer = strat.analyzers.trades.get_analysis()
        total_trades = trade_analyzer.total.closed if hasattr(trade_analyzer, 'total') else 0
        won_trades = trade_analyzer.won.total if hasattr(trade_analyzer, 'won') else 0
        lost_trades = trade_analyzer.lost.total if hasattr(trade_analyzer, 'lost') else 0
        win_rate = (won_trades / total_trades * 100) if total_trades > 0 else 0

        logger.info("Total Trades: %d", total_trades)
        logger.info("Win Rate: %.2f%% (%d/%d)", win_rate, won_trades, total_trades)

        # Drawdown analysis
        drawdown = strat.analyzers.drawdown.get_analysis()
        max_drawdown = drawdown.max.drawdown if hasattr(drawdown, 'max') else 0

        logger.info("Maximum Drawdown: %.2f%%", max_drawdown)

        # Sharpe ratio
        sharpe = strat.analyzers.sharpe.get_analysis()
        sharpe_ratio = sharpe.sharperatio if hasattr(sharpe, 'sharperatio') else 0

        logger.info("Sharpe Ratio: %.2f", sharpe_ratio)

    def get_results(self) -> Dict:
        """Get formatted results for display.

        Returns:
            Dict with key performance metrics
        """
        if not self.results:
            return {"error": "No backtest results available"}

        strat = self.results[0]

        # Get final portfolio value
        portfolio_value = self.cerebro.broker.getvalue()
        profit = portfolio_value - self.config.ACCOUNT_BALANCE
        profit_pct = (profit / self.config.ACCOUNT_BALANCE) * 100

        # Trade analysis
        trade_analyzer = strat.analyzers.trades.get_analysis()
        total_trades = trade_analyzer.total.closed if hasattr(trade_analyzer, 'total') else 0
        won_trades = trade_analyzer.won.total if hasattr(trade_analyzer, 'won') else 0
        win_rate = (won_trades / total_trades * 100) if total_trades > 0 else 0

        # Drawdown analysis
        drawdown = strat.analyzers.drawdown.get_analysis()
        max_drawdown = drawdown.max.drawdown if hasattr(drawdown, 'max') else 0

        # Sharpe ratio
        sharpe = strat.analyzers.sharpe.get_analysis()
        sharpe_ratio = sharpe.sharperatio if hasattr(sharpe, 'sharperatio') else 0

        return {
            "initial_balance": "$%.2f" % self.config.ACCOUNT_BALANCE,
            "final_balance": "$%.2f" % portfolio_value,
            "net_profit": "$%.2f (%.2f%%)" % (profit, profit_pct),
            "total_trades": total_trades,
            "win_rate": "%.2f%%" % win_rate,
            "max_drawdown": "%.2f%%" % max_drawdown,
            "sharpe_ratio": "%.2f" % sharpe_ratio
        }

    def get_all_trades(self) -> dict:
        """Get detailed list of all trades made during the backtest.

        Returns:
            dict: Dictionary with symbol keys containing lists of trade details
        """
        if not self.results:
            return {"error": "No backtest results available"}

        logger.info("Extracting trades from backtest results...")
        trades_by_symbol = {}

        # Try to extract trades from the backtest strategy using trade_analyzer
        try:
            # For each strategy in results (usually just one)
            for strat_idx, strat in enumerate(self.results):
                # Get the trade analyzer
                trade_analyzer = strat.analyzers.trades.get_analysis()
                logger.info("Processing trade analyzer data (strategy %d/%d)", strat_idx+1, len(self.results))

                # Extract trades from the log messages - more reliable than trying
                # to parse the complex trade_analyzer structure directly
                try:
                    with open('trading_bot.log', 'r') as log_file:
                        lines = log_file.readlines()
                        logger.info("Loaded %d log lines to analyze for trades", len(lines))

                    current_symbol = None
                    current_trade = {}
                    trades = []

                    # Find the latest backtest run
                    start_idx = 0
                    for i, line in enumerate(reversed(lines)):
                        if "Starting backtest..." in line:
                            start_idx = len(lines) - i - 1
                            logger.info("Found backtest start at line %d", start_idx)
                            break

                    # Process lines starting from the latest backtest run
                    logger.info("Processing log entries from line %d to extract trades", start_idx)
                    trades_found = 0

                    for i, line in enumerate(lines[start_idx:], start_idx):
                        # Extract BUY signal info
                        if ": BUY signal at " in line:
                            try:
                                # Format: "TQQQ: BUY signal at 58.26, 498 shares"
                                parts = line.strip().split(": BUY signal at ")
                                if len(parts) >= 2:
                                    symbol_part = parts[0].split(" - ")[-1].strip()
                                    signal_info = parts[1].strip()

                                    # Extract price and shares more safely
                                    price_match = None
                                    shares_match = None

                                    if "," in signal_info:
                                        price_str = signal_info.split(",")[0].strip()
                                        shares_part = signal_info.split(",")[1].strip()

                                        # Extract shares
                                        if "shares" in shares_part:
                                            shares_match = shares_part.split("shares")[0].strip()
                                    else:
                                        # If no comma, try to extract price directly
                                        price_str = signal_info

                                    # Try to convert price to float
                                    try:
                                        price_match = float(price_str)
                                    except ValueError:
                                        logger.warning("Could not parse price from line: %s", line.strip())
                                        continue

                                    # Try to convert shares to int
                                    try:
                                        if shares_match:
                                            shares = int(shares_match)
                                        else:
                                            # If we can't find shares, use a default or look at next lines
                                            for next_line in lines[i+1:i+5]:  # Look a few lines ahead
                                                if "shares" in next_line and symbol_part in next_line:
                                                    potential_shares = next_line.split("shares")[0].strip().split(" ")[-1]
                                                    shares = int(potential_shares)
                                                    break
                                            else:
                                                # Default if we can't find shares
                                                shares = 100
                                    except (ValueError, IndexError):
                                        # Default to 100 shares if can't parse
                                        shares = 100

                                    logger.debug("Found BUY signal for %s at price %.2f, shares %d", symbol_part, price_match, shares)
                                    current_symbol = symbol_part
                                    current_trade = {
                                        'symbol': current_symbol,
                                        'action': 'BUY',
                                        'entry_date': line.split(" - ")[0].strip(),
                                        'entry_price': price_match,
                                        'size': shares,
                                    }
                            except Exception as e:
                                logger.warning("Error parsing BUY signal: %s", e)
                                current_trade = {}
                                continue

                        # Look for BUY executed messages to get actual entry price
                        if current_trade and current_symbol and ": BUY executed at " in line and current_symbol in line:
                            try:
                                price_str = line.split("BUY executed at ")[1].strip().split(" ")[0]
                                current_trade['entry_price'] = float(price_str)
                                logger.debug("Updated entry price for %s to %.2f", current_symbol, current_trade['entry_price'])
                            except (IndexError, ValueError) as e:
                                logger.warning("Error parsing BUY executed price: %s", e)

                        # Look for stop loss and take profit messages
                        if current_trade and current_symbol and ": Stop loss: " in line and current_symbol in line:
                            try:
                                sl_tp_parts = line.split("Stop loss: ")[1].strip().split(", Take profit: ")
                                if len(sl_tp_parts) == 2:
                                    current_trade['stop_loss'] = float(sl_tp_parts[0])
                                    current_trade['take_profit'] = float(sl_tp_parts[1])
                                    logger.debug("Added SL/TP for %s: SL=%.2f, TP=%.2f", current_symbol, current_trade['stop_loss'], current_trade['take_profit'])
                            except (IndexError, ValueError) as e:
                                logger.warning("Error parsing stop loss/take profit: %s", e)

                        # Look for SELL executed messages
                        if current_trade and current_symbol and ": SELL executed at " in line and current_symbol in line:
                            try:
                                price_str = line.split("SELL executed at ")[1].strip().split(" ")[0]
                                current_trade['exit_price'] = float(price_str)
                                current_trade['exit_date'] = line.split(" - ")[0].strip()
                                logger.debug("Found SELL for %s at price %.2f", current_symbol, current_trade['exit_price'])
                            except (IndexError, ValueError) as e:
                                logger.warning("Error parsing SELL executed price: %s", e)

                        # Look for P&L messages
                        if current_trade and current_symbol and ": P&L: $" in line and current_symbol in line:
                            try:
                                # Format: "TQQQ: P&L: $0.03 (0.06%)"
                                pnl_parts = line.split("P&L: $")[1].strip()
                                pnl_value = float(pnl_parts.split(" ")[0])

                                # Extract percentage from format like (0.06%)
                                pct_str = pnl_parts.split("(")[1].split(")")[0].strip("%")
                                pnl_pct = float(pct_str)

                                current_trade['pnl'] = pnl_value
                                current_trade['pnl_pct'] = pnl_pct
                                current_trade['is_win'] = pnl_value > 0

                                # Calculate duration in bars as 10 (approximate)
                                current_trade['duration_bars'] = 10

                                # Complete trade record - add to trades list
                                if 'exit_price' in current_trade and 'entry_price' in current_trade:
                                    trades.append(dict(current_trade))  # Make a copy
                                    trades_found += 1
                                    logger.debug("Completed trade record for %s: P&L=$%.2f (%.2f%%)", current_symbol, pnl_value, pnl_pct)
                                    current_trade = {}  # Reset for next trade
                            except (IndexError, ValueError) as e:
                                logger.warning("Error parsing P&L: %s", e)

                    logger.info("Found %d complete trades in log file", trades_found)

                    # Sort trades by symbol
                    for trade in trades:
                        symbol = trade['symbol']
                        if symbol not in trades_by_symbol:
                            trades_by_symbol[symbol] = []
                        trades_by_symbol[symbol].append(trade)

                    # Log the number of trades extracted
                    trade_count = sum(len(trades) for trades in trades_by_symbol.values())
                    if trade_count > 0:
                        logger.info("Successfully extracted %d trades from log file", trade_count)
                        for symbol, symbol_trades in trades_by_symbol.items():
                            logger.info("Found %d trades for %s", len(symbol_trades), symbol)
                    else:
                        logger.warning("No trades were found in the log file")

                except (IOError, ValueError) as e:
                    logger.warning("Error processing log file for trades: %s", e)

        except Exception as e:
            logger.warning("Error extracting trades from backtest results: %s", e)

        # Return empty result if no trades were found
        if not any(trades_by_symbol.values()):
            logger.warning("No trades were found in the backtest results")

        return trades_by_symbol


async def main() -> None:
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Trading Bot for TQQQ/SQQQ and other ETFs.")
    parser.add_argument(
        '--mode',
        type=str,
        choices=['live', 'backtest'],
        default='live',
        help="Operation mode: 'live' for live trading, 'backtest' for backtesting."
    )
    parser.add_argument(
        '--list-trades',
        action='store_true',
        help="List all trades from backtest (only works in backtest mode)"
    )
    args = parser.parse_args()

    is_kaggle = 'kaggle' in sys.modules
    config = TradingConfig()
    config.print_summary()

    if is_kaggle:
        logger.info("Kaggle environment detected. Forcing backtest mode.")
        args.mode = 'backtest'

    if args.mode == 'backtest':
        logger.info("Starting in backtest mode.")
        backtester = None
        try:
            backtester = Backtester(config)
            backtester.run()
            if backtester and backtester.results:
                results_summary = backtester.get_results()
                logger.info("Backtest Summary: %s", results_summary)

                # List all trades if requested
                if args.list_trades:
                    logger.info("Retrieving trade details...")
                    trades = backtester.get_all_trades()

                    # Print directly to stdout to ensure visibility
                    print("\n\n===== BACKTEST TRADES =====")

                    if 'error' in trades:
                        print("Error: %s" % trades['error'])
                    else:
                        total_win = 0
                        total_loss = 0
                        cumulative_pnl = 0.0

                        for symbol, symbol_trades in trades.items():
                            print("\nSymbol: %s (%d trades)" % (symbol, len(symbol_trades)))
                            print("-" * 100)
                            print("%-16s %-16s %-8s %-8s %-6s %-10s %-10s %-8s %-6s" % (
                                'Entry Date', 'Exit Date', 'Entry', 'Exit', 'Size', 'P&L ($)', 'P&L (%)', 'Duration', 'Result'))
                            print("-" * 100)

                            symbol_win = 0
                            symbol_loss = 0

                            # Sort trades by entry date
                            sorted_trades = sorted(symbol_trades, key=lambda x: x['entry_date'])

                            for trade in sorted_trades:
                                result = "WIN" if trade['is_win'] else "LOSS"
                                if trade['is_win']:
                                    symbol_win += 1
                                    total_win += 1
                                else:
                                    symbol_loss += 1
                                    total_loss += 1

                                cumulative_pnl += trade['pnl']

                                # Print trade details with explicit flush to ensure output
                                print("%-16s %-16s %-8.2f %-8.2f %-6d %-10.2f %-10.2f%% %-8s %-6s" % (
                                    trade['entry_date'], trade['exit_date'], trade['entry_price'], trade['exit_price'],
                                    trade['size'], trade['pnl'], trade['pnl_pct'], trade.get('duration_bars', 'N/A'), result))

                            # Print symbol summary
                            win_rate = (symbol_win / len(symbol_trades) * 100) if symbol_trades else 0
                            print("-" * 100)
                            print("Symbol Win Rate: %.2f%% (%d/%d)" % (win_rate, symbol_win, len(symbol_trades)))

                        # Calculate total trades
                        total_trades = total_win + total_loss

                        # Print overall statistics with a more prominent separator
                        print("\n" + "=" * 50)
                        print("             TRADE SUMMARY             ")
                        print("=" * 50)
                        print("Total Trades: %d" % total_trades)
                        print("Winners: %d, Losers: %d" % (total_win, total_loss))

                        # Only calculate win rate if there were trades
                        if total_trades > 0:
                            overall_win_rate = (total_win / total_trades * 100)
                            print("Win Rate: %.2f%%" % overall_win_rate)
                        else:
                            print("Win Rate: N/A (no trades)")

                        print("Total P&L: $%.2f" % cumulative_pnl)
                        print("=" * 50 + "\n")

                        # If no trades were found, show additional message
                        if total_trades == 0:
                            print("No trades were executed in this backtest run.")
                            print("This could be due to the following reasons:")
                            print(" - No signal conditions were met during the test period")
                            print(" - The trade analyzer didn't record trades properly")
                            print(" - The log file may not contain trade information")
                            print("\nTry running with different parameters or check the strategy implementation.")
            else:
                logger.error("Backtest did not complete successfully. No summary available.")
        except Exception as e:
            logger.exception("Error during backtest run: %s", e)
        return

    elif args.mode == 'live':
        if args.list_trades:
            print("--list-trades option is only available in backtest mode")
            return

        logger.info("Starting in live trading mode.")
        live_bot = None
        try:
            live_bot = TradingBot(use_ib=True)
            ib_connected = await live_bot.connect_ib()

            if ib_connected:
                logger.info("IB connection successful. Starting live trading loop.")
            else:
                logger.warning("IB connection failed. Continuing with cached/fallback data only.")
                live_bot.use_ib = False

            # Run the trading loop regardless of IB connection status
            await live_bot.run()

        except asyncio.CancelledError:
            logger.info("Live trading process cancelled.")
        except Exception as e:
            logger.exception("Error during live trading setup or run: %s", e)
        finally:
            if live_bot and live_bot.ib and live_bot.ib.isConnected():
                logger.info("Disconnecting IB from main.")
                live_bot.ib.disconnect()

    else:
        logger.error("Invalid mode specified: %s", args.mode)


if __name__ == "__main__":
    asyncio.run(main())
