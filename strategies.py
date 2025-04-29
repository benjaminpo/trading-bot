"""
Trading Strategies Module

Defines individual trading strategies and a manager to combine their signals.
"""
import logging
from abc import ABC, abstractmethod
from typing import Tuple, Dict

import pandas as pd
import numpy as np

from config import TradingConfig
from filters import apply_all_filters

logger = logging.getLogger(__name__)


class BaseStrategy(ABC):
    """Abstract base class for trading strategies."""
    def __init__(self, config: TradingConfig):
        self.config = config

    @abstractmethod
    def generate_signals(self, df: pd.DataFrame, symbol: str = None) -> Tuple[bool, bool]:
        """Generate buy and sell signals based on the strategy.

        Args:
            df: DataFrame with price data and indicators.
            symbol: Trading symbol being evaluated (for symbol-specific params)

        Returns:
            Tuple (buy_signal, sell_signal)
        """
        raise NotImplementedError


class RSIStrategy(BaseStrategy):
    """Trading strategy based on Relative Strength Index (RSI)."""
    def generate_signals(self, df: pd.DataFrame, symbol: str = None) -> Tuple[bool, bool]:
        """Generate signals based on RSI oversold/overbought levels and divergence."""
        if df.empty or 'RSI' not in df.columns or df['RSI'].isnull().all():
            return False, False

        latest_rsi = df['RSI'].iloc[-1]
        if np.isnan(latest_rsi):
            return False, False

        # Use symbol-specific parameters if available
        if symbol:
            rsi_oversold = self.config.get_symbol_param(symbol, 'RSI_OVERSOLD', self.config.RSI_OVERSOLD)
            rsi_overbought = self.config.get_symbol_param(symbol, 'RSI_OVERBOUGHT', self.config.RSI_OVERBOUGHT)
        else:
            rsi_oversold = self.config.RSI_OVERSOLD
            rsi_overbought = self.config.RSI_OVERBOUGHT

        # Basic oversold/overbought signals
        rsi_is_oversold = latest_rsi < rsi_oversold
        rsi_is_overbought = latest_rsi > rsi_overbought

        # Enhance with confirmation: look for RSI turning back up after being oversold
        rsi_turning_up = False
        rsi_turning_down = False
        strong_reversal_up = False
        strong_reversal_down = False

        # New: Add pattern detection for RSI slopes and shapes
        rsi_forming_higher_low = False
        rsi_forming_lower_high = False
        rsi_u_shaped_bottom = False
        rsi_inverted_u_top = False

        if len(df) >= 5 and 'RSI' in df.columns:
            # Get RSI values for the last few bars
            rsi_values = df['RSI'].iloc[-5:].values if len(df) >= 5 else df['RSI'].iloc[-3:].values

            if not any(np.isnan(rsi_values)):
                # RSI was below oversold and is now turning up
                if rsi_values[-3] < rsi_oversold and rsi_values[-2] < rsi_oversold and rsi_values[-1] > rsi_values[-2]:
                    rsi_turning_up = True

                    # If the turn is strong, it's a higher quality signal
                    if rsi_values[-1] > rsi_values[-2] + 3:  # At least 3 point jump
                        strong_reversal_up = True

                    logger.debug("RSI turning up from oversold detected: %s (strong=%s)", rsi_values, strong_reversal_up)

                # RSI was above overbought and is now turning down
                if rsi_values[-3] > rsi_overbought and rsi_values[-2] > rsi_overbought and rsi_values[-1] < rsi_values[-2]:
                    rsi_turning_down = True

                    # If the turn is strong, it's a higher quality signal
                    if rsi_values[-1] < rsi_values[-2] - 3:  # At least 3 point drop
                        strong_reversal_down = True

                    logger.debug("RSI turning down from overbought detected: %s (strong=%s)", rsi_values, strong_reversal_down)

                # Additional check for RSI momentum - is RSI accelerating in its move
                if len(rsi_values) >= 5:
                    # Calculate "momentum" of RSI itself
                    rsi_momentum_1 = rsi_values[-1] - rsi_values[-2]
                    rsi_momentum_2 = rsi_values[-2] - rsi_values[-3]

                    rsi_accelerating_up = rsi_momentum_1 > 0 and rsi_momentum_1 > rsi_momentum_2  # Increasing upward momentum
                    rsi_accelerating_down = rsi_momentum_1 < 0 and rsi_momentum_1 < rsi_momentum_2  # Increasing downward momentum

                    # If RSI is just coming out of oversold zone and accelerating upward
                    if rsi_values[-2] <= rsi_oversold + 5 and rsi_values[-1] > rsi_oversold and rsi_accelerating_up:
                        strong_reversal_up = True
                        logger.debug("RSI showing strong upward momentum near oversold zone")

                    # If RSI is just coming out of overbought zone and accelerating downward
                    if rsi_values[-2] >= rsi_overbought - 5 and rsi_values[-1] < rsi_overbought and rsi_accelerating_down:
                        strong_reversal_down = True
                        logger.debug("RSI showing strong downward momentum near overbought zone")

                # New: Detect RSI patterns (higher lows, u-shaped bottom, etc.)
                if len(rsi_values) >= 5:
                    # Higher low pattern (bullish) - second low is higher than first low
                    if (rsi_values[-5] > rsi_values[-4] and
                        rsi_values[-4] < rsi_values[-3] and
                        rsi_values[-3] > rsi_values[-2] and
                        rsi_values[-2] < rsi_values[-1] and
                        rsi_values[-2] > rsi_values[-4]):
                        rsi_forming_higher_low = True
                        logger.debug("RSI forming higher low pattern: %s", rsi_values)

                    # Lower high pattern (bearish) - second high is lower than first high
                    if (rsi_values[-5] < rsi_values[-4] and
                        rsi_values[-4] > rsi_values[-3] and
                        rsi_values[-3] < rsi_values[-2] and
                        rsi_values[-2] > rsi_values[-1] and
                        rsi_values[-2] < rsi_values[-4]):
                        rsi_forming_lower_high = True
                        logger.debug("RSI forming lower high pattern: %s", rsi_values)

                    # U-shaped bottom (stronger bullish reversal)
                    if (rsi_values[-5] > rsi_values[-4] and
                        rsi_values[-4] > rsi_values[-3] and
                        rsi_values[-3] < rsi_values[-2] and
                        rsi_values[-2] < rsi_values[-1] and
                        rsi_values[-1] >= rsi_values[-5]):
                        rsi_u_shaped_bottom = True
                        logger.debug("RSI forming U-shaped bottom: %s", rsi_values)

                    # Inverted U top (stronger bearish reversal)
                    if (rsi_values[-5] < rsi_values[-4] and
                        rsi_values[-4] < rsi_values[-3] and
                        rsi_values[-3] > rsi_values[-2] and
                        rsi_values[-2] > rsi_values[-1] and
                        rsi_values[-1] <= rsi_values[-5]):
                        rsi_inverted_u_top = True
                        logger.debug("RSI forming inverted U-shaped top: %s", rsi_values)

        # Implement RSI divergence detection
        bullish_divergence = False
        bearish_divergence = False
        strong_bullish_divergence = False
        strong_bearish_divergence = False

        # Look for divergence over a larger window
        divergence_lookback = 15  # Increased from 10 to 15 for better divergence detection
        if len(df) > divergence_lookback:
            # Find recent low points in price and RSI
            price_data = df['Close'].iloc[-divergence_lookback:].values
            rsi_data = df['RSI'].iloc[-divergence_lookback:].values

            if not any(np.isnan(rsi_data)) and not any(np.isnan(price_data)):
                # Detect if price made a lower low but RSI made a higher low (bullish divergence)
                price_lows = []
                rsi_lows = []

                for i in range(2, divergence_lookback-2):
                    # Local price minimum
                    if (price_data[i] < price_data[i-1] and price_data[i] < price_data[i-2] and
                        price_data[i] < price_data[i+1] and price_data[i] < price_data[i+2]):
                        price_lows.append((i, price_data[i]))

                    # Local RSI minimum
                    if (rsi_data[i] < rsi_data[i-1] and rsi_data[i] < rsi_data[i-2] and
                        rsi_data[i] < rsi_data[i+1] and rsi_data[i] < rsi_data[i+2]):
                        rsi_lows.append((i, rsi_data[i]))

                # Check for bullish divergence with clear criteria
                if len(price_lows) >= 2 and len(rsi_lows) >= 2:
                    # Sort by time index
                    price_lows.sort(key=lambda x: x[0])
                    rsi_lows.sort(key=lambda x: x[0])

                    # Check if price made lower low but RSI made higher low
                    if price_lows[-1][1] < price_lows[-2][1] and rsi_lows[-1][1] > rsi_lows[-2][1]:
                        bullish_divergence = True

                        # Check if it's a strong divergence (bigger differences)
                        price_divergence_pct = (price_lows[-2][1] - price_lows[-1][1]) / price_lows[-2][1]
                        rsi_divergence_pct = (rsi_lows[-1][1] - rsi_lows[-2][1]) / rsi_lows[-2][1]

                        if price_divergence_pct > 0.015 and rsi_divergence_pct > 0.04:  # Adjusted thresholds
                            strong_bullish_divergence = True

                        logger.debug("RSI Bullish divergence detected (strong=%s)", strong_bullish_divergence)

                # Find price and RSI highs for bearish divergence
                price_highs = []
                rsi_highs = []

                for i in range(2, divergence_lookback-2):
                    # Local price maximum
                    if (price_data[i] > price_data[i-1] and price_data[i] > price_data[i-2] and
                        price_data[i] > price_data[i+1] and price_data[i] > price_data[i+2]):
                        price_highs.append((i, price_data[i]))

                    # Local RSI maximum
                    if (rsi_data[i] > rsi_data[i-1] and rsi_data[i] > rsi_data[i-2] and
                        rsi_data[i] > rsi_data[i+1] and rsi_data[i] > rsi_data[i+2]):
                        rsi_highs.append((i, rsi_data[i]))

                # Check for bearish divergence with clear criteria
                if len(price_highs) >= 2 and len(rsi_highs) >= 2:
                    # Sort by time index
                    price_highs.sort(key=lambda x: x[0])
                    rsi_highs.sort(key=lambda x: x[0])

                    # Check if price made higher high but RSI made lower high
                    if price_highs[-1][1] > price_highs[-2][1] and rsi_highs[-1][1] < rsi_highs[-2][1]:
                        bearish_divergence = True

                        # Check if it's a strong divergence (bigger differences)
                        price_divergence_pct = (price_highs[-1][1] - price_highs[-2][1]) / price_highs[-2][1]
                        rsi_divergence_pct = (rsi_highs[-2][1] - rsi_highs[-1][1]) / rsi_highs[-2][1]

                        if price_divergence_pct > 0.015 and rsi_divergence_pct > 0.04:  # Adjusted thresholds
                            strong_bearish_divergence = True

                        logger.debug("RSI Bearish divergence detected (strong=%s)", strong_bearish_divergence)

        # Analyze price action for confirmation
        price_confirms_bullish = False
        price_confirms_bearish = False
        strong_bullish_price_action = False
        strong_bearish_price_action = False

        if len(df) >= 3 and 'Close' in df.columns:
            # Get recent closes for confirmation
            recent_closes = df['Close'].iloc[-3:].values

            if not any(np.isnan(recent_closes)):
                # Simple price confirmation (direction change)
                price_confirms_bullish = recent_closes[-1] > recent_closes[-2]
                price_confirms_bearish = recent_closes[-1] < recent_closes[-2]

                # Check for stronger price confirmation (consecutive closes in same direction)
                if len(df) >= 4:
                    four_closes = df['Close'].iloc[-4:].values
                    strong_bullish_price_action = four_closes[-1] > four_closes[-2] > four_closes[-3]
                    strong_bearish_price_action = four_closes[-1] < four_closes[-2] < four_closes[-3]

                # New: Detect if price closed above/below key moving averages
                if 'SMA_short' in df.columns:
                    price_above_ma = df['Close'].iloc[-1] > df['SMA_short'].iloc[-1]
                    price_below_ma = df['Close'].iloc[-1] < df['SMA_short'].iloc[-1]

                    # Price crossing above MA with positive RSI momentum is stronger bullish signal
                    if (price_above_ma and
                        df['Close'].iloc[-2] < df['SMA_short'].iloc[-2] and
                        latest_rsi > df['RSI'].iloc[-2]):
                        strong_bullish_price_action = True

                    # Price crossing below MA with negative RSI momentum is stronger bearish signal
                    if (price_below_ma and
                        df['Close'].iloc[-2] > df['SMA_short'].iloc[-2] and
                        latest_rsi < df['RSI'].iloc[-2]):
                        strong_bearish_price_action = True

        # Check for volume confirmation
        volume_confirms = False
        high_volume = False

        if 'Volume' in df.columns and len(df) >= 5:
            avg_volume = df['Volume'].iloc[-5:-2].mean()
            current_volume = df['Volume'].iloc[-1]

            if not np.isnan(avg_volume) and not np.isnan(current_volume) and avg_volume > 0:
                volume_ratio = current_volume / avg_volume
                volume_confirms = volume_ratio > 1.1  # 10% above average
                high_volume = volume_ratio > 1.3  # 30% above average (reduced from 50%)

                logger.debug("Volume analysis: current=%s, avg=%s, ratio=%.2f, confirms=%s, high=%s",
                           current_volume, avg_volume, volume_ratio, volume_confirms, high_volume)

        # Check trend context via moving averages
        trend_is_up = False
        trend_is_down = False
        strong_trend = False

        if 'SMA_short' in df.columns and 'SMA_long' in df.columns:
            short_ma = df['SMA_short'].iloc[-1]
            long_ma = df['SMA_long'].iloc[-1]

            if not np.isnan(short_ma) and not np.isnan(long_ma) and long_ma > 0:
                # Basic trend direction
                trend_is_up = short_ma > long_ma
                trend_is_down = short_ma < long_ma

                # Calculate trend strength
                trend_strength = abs(short_ma - long_ma) / long_ma
                strong_trend = trend_strength > 0.015  # Reduced from 2% to 1.5% difference

                logger.debug("Trend analysis: up=%s, down=%s, strength=%.2f%%, strong=%s",
                           trend_is_up, trend_is_down, trend_strength * 100, strong_trend)

        # Generate signals with weighted components
        # =========== BUY SIGNALS =============
        # Strong buy conditions - enhanced with pattern recognition
        strong_buy_conditions = (
            (rsi_is_oversold and strong_reversal_up) or
            strong_bullish_divergence or
            (bullish_divergence and strong_bullish_price_action) or
            # Add new pattern-based conditions
            (rsi_forming_higher_low and trend_is_up and strong_bullish_price_action) or
            (rsi_u_shaped_bottom and price_confirms_bullish)
        )

        # Medium buy conditions
        medium_buy_conditions = (
            (rsi_is_oversold and rsi_turning_up) or
            bullish_divergence or
            (latest_rsi < rsi_oversold + 5 and strong_bullish_price_action) or
            # Add new pattern recognition
            (rsi_forming_higher_low and price_confirms_bullish)
        )

        # Generate final buy signal with appropriate confirmations
        buy_signal = (
            # Strong conditions need only basic confirmation
            (strong_buy_conditions and price_confirms_bullish) or
            # Medium conditions need stronger confirmation
            (medium_buy_conditions and price_confirms_bullish and (trend_is_up or volume_confirms))
        )

        # Provide a signal quality metric for weighted strategy combination
        buy_quality = 1.0
        if strong_buy_conditions and high_volume:
            buy_quality = 1.4  # Increased from 1.3 to 1.4 for highest quality signal
        elif strong_buy_conditions or (medium_buy_conditions and strong_bullish_price_action):
            buy_quality = 1.25  # Increased from 1.2 to 1.25 for high quality signal

        # =========== SELL SIGNALS =============
        # Strong sell conditions - be more selective to avoid premature exits
        strong_sell_conditions = (
            (rsi_is_overbought and strong_reversal_down) or
            strong_bearish_divergence or
            (bearish_divergence and strong_bearish_price_action and high_volume) or
            # Add pattern-based conditions for stronger sells
            (rsi_inverted_u_top and price_confirms_bearish) or
            (rsi_forming_lower_high and trend_is_down and strong_bearish_price_action)
        )

        # Medium sell conditions
        medium_sell_conditions = (
            (rsi_is_overbought and rsi_turning_down) or
            bearish_divergence or
            (latest_rsi > rsi_overbought - 5 and strong_bearish_price_action) or
            # Add pattern recognition
            (rsi_forming_lower_high and price_confirms_bearish)
        )

        # Generate final sell signal with appropriate confirmations
        # Make it more selective about exits, especially in uptrends
        if trend_is_up and not strong_trend:
            # In mild uptrend, only exit on very strong signals
            sell_signal = strong_sell_conditions and price_confirms_bearish and high_volume
        else:
            # In downtrend or strong trend reversal, can be less strict
            sell_signal = (
                (strong_sell_conditions and price_confirms_bearish) or
                (medium_sell_conditions and price_confirms_bearish and (trend_is_down or high_volume))
            )

        # Provide a signal quality metric for weighted strategy combination
        sell_quality = 1.0
        if strong_sell_conditions and high_volume:
            sell_quality = 1.4  # Increased from 1.3 to 1.4 for highest quality signal
        elif strong_sell_conditions or (medium_sell_conditions and strong_bearish_price_action):
            sell_quality = 1.25  # Increased from 1.2 to 1.25 for high quality signal

        # Add quality metrics to the signals
        all_signals = {'buy': buy_signal, 'sell': sell_signal}
        if buy_signal:
            all_signals['buy_quality'] = buy_quality
        if sell_signal:
            all_signals['sell_quality'] = sell_quality

        # Log detailed signal components for debugging
        if buy_signal or sell_signal:
            logger.debug(
                "RSI signal analysis for %s: oversold=%s, overbought=%s, turning_up=%s, turning_down=%s, "
                "strong_up=%s, strong_down=%s, higher_low=%s, lower_high=%s, u_bottom=%s, inverted_u=%s, "
                "divergence_bull=%s, divergence_bear=%s, strong_bull_div=%s, strong_bear_div=%s, "
                "price_bull=%s, price_bear=%s, volume_confirms=%s, high_volume=%s, "
                "trend_up=%s, trend_down=%s, strong_trend=%s, SIGNAL=%s (quality=%.1f)",
                symbol,
                rsi_is_oversold, rsi_is_overbought, rsi_turning_up, rsi_turning_down,
                strong_reversal_up, strong_reversal_down, rsi_forming_higher_low, rsi_forming_lower_high,
                rsi_u_shaped_bottom, rsi_inverted_u_top,
                bullish_divergence, bearish_divergence, strong_bullish_divergence, strong_bearish_divergence,
                price_confirms_bullish, price_confirms_bearish,
                volume_confirms, high_volume,
                trend_is_up, trend_is_down, strong_trend,
                "BUY" if buy_signal else ("SELL" if sell_signal else "NONE"),
                buy_quality if buy_signal else (sell_quality if sell_signal else 0.0)
            )

        return buy_signal, sell_signal


class MFIStrategy(BaseStrategy):
    """Trading strategy based on Money Flow Index (MFI)."""
    def generate_signals(self, df: pd.DataFrame, symbol: str = None) -> Tuple[bool, bool]:
        """Generate signals based on MFI oversold/overbought levels and divergence."""
        if not self.config.USE_MFI or df.empty or 'MFI' not in df.columns or \
                df['MFI'].isnull().all():
            return False, False

        latest_mfi = df['MFI'].iloc[-1]
        if np.isnan(latest_mfi):
            return False, False

        # Use symbol-specific parameters if available
        if symbol:
            mfi_oversold_level = self.config.get_symbol_param(symbol, 'MFI_OVERSOLD', self.config.MFI_OVERSOLD)
            mfi_overbought_level = self.config.get_symbol_param(symbol, 'MFI_OVERBOUGHT', self.config.MFI_OVERBOUGHT)
        else:
            mfi_oversold_level = self.config.MFI_OVERSOLD
            mfi_overbought_level = self.config.MFI_OVERBOUGHT

        # Special case for TQQQ based on successful backtest
        if symbol == 'TQQQ':
            # Slightly adjusted levels for TQQQ based on backtest performance
            mfi_oversold_level = 30  # Adjusted from standard 20
            mfi_overbought_level = 75  # Adjusted from standard 80

        mfi_is_oversold = latest_mfi < mfi_oversold_level
        mfi_is_overbought = latest_mfi > mfi_overbought_level

        # Check if MFI is turning up from oversold or down from overbought with more robust conditions
        mfi_turning_up = False
        mfi_turning_down = False
        strong_reversal_up = False
        strong_reversal_down = False
        recovery_from_oversold = False  # New flag for when MFI is recovering from oversold

        # New pattern detection variables
        mfi_forming_higher_low = False
        mfi_forming_lower_high = False
        mfi_double_bottom = False
        mfi_double_top = False

        if len(df) >= 5 and not df['MFI'].iloc[-5:].isnull().any():
            mfi_values = df['MFI'].iloc[-5:].values

            # More robust turning up detection - require at least 2 bars below oversold
            # and look for stronger momentum coming out of oversold zone
            if (mfi_values[-3] < mfi_oversold_level and
                mfi_values[-2] < mfi_oversold_level and
                mfi_values[-1] > mfi_values[-2]):

                mfi_turning_up = True

                # Check for strong reversal - significant increase in MFI
                if mfi_values[-1] > mfi_values[-2] * 1.05:  # 5% increase
                    strong_reversal_up = True

                logger.debug("MFI turning up from oversold: %s (strong=%s)", mfi_values, strong_reversal_up)

            # Add check for MFI just coming out of oversold range - important for early buy signals
            if (mfi_values[-2] < mfi_oversold_level and
                mfi_values[-1] >= mfi_oversold_level and
                mfi_values[-1] > mfi_values[-2]):
                recovery_from_oversold = True
                logger.debug("MFI recovering from below oversold to above: %s -> %s",
                           mfi_values[-2], mfi_values[-1])

            # More robust turning down detection - require at least 2 bars above overbought
            if (mfi_values[-3] > mfi_overbought_level and
                mfi_values[-2] > mfi_overbought_level and
                mfi_values[-1] < mfi_values[-2]):

                mfi_turning_down = True

                # Check for strong reversal - significant decrease in MFI
                if mfi_values[-1] < mfi_values[-2] * 0.95:  # 5% decrease
                    strong_reversal_down = True

                logger.debug("MFI turning down from overbought: %s (strong=%s)", mfi_values, strong_reversal_down)

            # TQQQ specific - detect early momentum shift even if not oversold/overbought
            if symbol == 'TQQQ' and len(mfi_values) >= 4:
                # Check for reversal from downtrend in MFI
                if (mfi_values[-4] > mfi_values[-3] > mfi_values[-2] and  # Downtrend
                    mfi_values[-1] > mfi_values[-2] * 1.03):  # Sudden reversal with 3%+ gain
                    mfi_turning_up = True
                    logger.debug("TQQQ MFI momentum shift up detected: %s", mfi_values)

                # Check for reversal from uptrend in MFI
                if (mfi_values[-4] < mfi_values[-3] < mfi_values[-2] and  # Uptrend
                    mfi_values[-1] < mfi_values[-2] * 0.97):  # Sudden reversal with 3%+ drop
                    mfi_turning_down = True
                    logger.debug("TQQQ MFI momentum shift down detected: %s", mfi_values)

            # Add momentum analysis for MFI
            if len(mfi_values) >= 4:
                # Calculate the rate of change in MFI
                mfi_roc_1 = mfi_values[-1] - mfi_values[-2]  # Current rate of change
                mfi_roc_2 = mfi_values[-2] - mfi_values[-3]  # Previous rate of change

                # Detect acceleration in MFI movement
                mfi_accelerating_up = mfi_roc_1 > 0 and mfi_roc_1 > mfi_roc_2
                mfi_accelerating_down = mfi_roc_1 < 0 and mfi_roc_1 < mfi_roc_2

                if (mfi_is_oversold or mfi_values[-2] < mfi_oversold_level) and mfi_accelerating_up:
                    strong_reversal_up = True
                    logger.debug("MFI accelerating upward from oversold zone")

                if (mfi_is_overbought or mfi_values[-2] > mfi_overbought_level) and mfi_accelerating_down:
                    strong_reversal_down = True
                    logger.debug("MFI accelerating downward from overbought zone")

            # Add pattern detection for MFI
            if len(df) >= 10:
                extended_mfi = df['MFI'].iloc[-10:].values

                # Higher low pattern - second low is higher than first low
                if len(extended_mfi) >= 6:
                    # Look for local minima
                    minima_indices = []
                    for i in range(1, len(extended_mfi)-1):
                        if (extended_mfi[i] < extended_mfi[i-1] and
                            extended_mfi[i] < extended_mfi[i+1]):
                            minima_indices.append(i)

                    # Check for higher low pattern
                    if len(minima_indices) >= 2 and minima_indices[-1] > minima_indices[-2]:
                        recent_min = extended_mfi[minima_indices[-1]]
                        prev_min = extended_mfi[minima_indices[-2]]

                        if recent_min > prev_min:
                            mfi_forming_higher_low = True
                            logger.debug("MFI forming higher low pattern: %.2f -> %.2f", prev_min, recent_min)

                # Lower high pattern - second high is lower than first high
                if len(extended_mfi) >= 6:
                    # Look for local maxima
                    maxima_indices = []
                    for i in range(1, len(extended_mfi)-1):
                        if (extended_mfi[i] > extended_mfi[i-1] and
                            extended_mfi[i] > extended_mfi[i+1]):
                            maxima_indices.append(i)

                    # Check for lower high pattern
                    if len(maxima_indices) >= 2 and maxima_indices[-1] > maxima_indices[-2]:
                        recent_max = extended_mfi[maxima_indices[-1]]
                        prev_max = extended_mfi[maxima_indices[-2]]

                        if recent_max < prev_max:
                            mfi_forming_lower_high = True
                            logger.debug("MFI forming lower high pattern: %.2f -> %.2f", prev_max, recent_max)

                # Double bottom pattern (W formation) - bullish
                if len(minima_indices) >= 2:
                    # Two minima of similar levels with a peak in between
                    if abs(extended_mfi[minima_indices[-1]] - extended_mfi[minima_indices[-2]]) < 5:
                        # Check if there's a peak between the two minima
                        between_indices = list(range(minima_indices[-2]+1, minima_indices[-1]))
                        if between_indices and max(extended_mfi[i] for i in between_indices) > extended_mfi[minima_indices[-1]] + 5:
                            mfi_double_bottom = True
                            logger.debug("MFI forming double bottom pattern (W)")

                # Double top pattern (M formation) - bearish
                if len(maxima_indices) >= 2:
                    # Two maxima of similar levels with a trough in between
                    if abs(extended_mfi[maxima_indices[-1]] - extended_mfi[maxima_indices[-2]]) < 5:
                        # Check if there's a trough between the two maxima
                        between_indices = list(range(maxima_indices[-2]+1, maxima_indices[-1]))
                        if between_indices and min(extended_mfi[i] for i in between_indices) < extended_mfi[maxima_indices[-1]] - 5:
                            mfi_double_top = True
                            logger.debug("MFI forming double top pattern (M)")

        # Implement more sophisticated divergence detection
        divergence_lookback = 15  # Increased from 10 to 15 for better detection
        bullish_divergence = False
        bearish_divergence = False
        strong_bullish_divergence = False
        strong_bearish_divergence = False
        hidden_bullish_divergence = False
        hidden_bearish_divergence = False

        if len(df) > divergence_lookback:
            # Get price and MFI data for divergence calculation
            price_data = df['Close'].iloc[-divergence_lookback:].values
            mfi_data = df['MFI'].iloc[-divergence_lookback:].values

            if not any(np.isnan(mfi_data)) and not any(np.isnan(price_data)):
                # Find local price lows and MFI lows for bullish divergence
                price_lows = []
                mfi_lows = []

                # Find local price and MFI lows
                for i in range(2, divergence_lookback-2):
                    # Local price minimum
                    if (price_data[i] < price_data[i-1] and price_data[i] < price_data[i-2] and
                        price_data[i] < price_data[i+1] and price_data[i] < price_data[i+2]):
                        price_lows.append((i, price_data[i]))

                    # Local MFI minimum
                    if (mfi_data[i] < mfi_data[i-1] and mfi_data[i] < mfi_data[i-2] and
                        mfi_data[i] < mfi_data[i+1] and mfi_data[i] < mfi_data[i+2]):
                        mfi_lows.append((i, mfi_data[i]))

                # Find local price and MFI highs for bearish divergence
                price_highs = []
                mfi_highs = []

                for i in range(2, divergence_lookback-2):
                    # Local price maximum
                    if (price_data[i] > price_data[i-1] and price_data[i] > price_data[i-2] and
                        price_data[i] > price_data[i+1] and price_data[i] > price_data[i+2]):
                        price_highs.append((i, price_data[i]))

                    # Local MFI maximum
                    if (mfi_data[i] > mfi_data[i-1] and mfi_data[i] > mfi_data[i-2] and
                        mfi_data[i] > mfi_data[i+1] and mfi_data[i] > mfi_data[i+2]):
                        mfi_highs.append((i, mfi_data[i]))

                # Check for bullish divergence (price making lower lows but MFI making higher lows)
                if len(price_lows) >= 2 and len(mfi_lows) >= 2:
                    # Sort by index (time)
                    price_lows.sort(key=lambda x: x[0])
                    mfi_lows.sort(key=lambda x: x[0])

                    # Check most recent lows for divergence
                    if (price_lows[-1][1] < price_lows[-2][1] and  # Lower price low
                        mfi_lows[-1][1] > mfi_lows[-2][1]):        # Higher MFI low
                        bullish_divergence = True

                        # Calculate divergence strength
                        price_decline = (price_lows[-2][1] - price_lows[-1][1]) / price_lows[-2][1]
                        mfi_increase = (mfi_lows[-1][1] - mfi_lows[-2][1]) / mfi_lows[-2][1]

                        # Strong divergence when price drops significantly but MFI increases significantly
                        if price_decline > 0.015 and mfi_increase > 0.08:  # Adjusted thresholds
                            strong_bullish_divergence = True

                        logger.debug("MFI Bullish Divergence detected: price low=%.2f->%.2f, MFI low=%.2f->%.2f (strong=%s)",
                                   price_lows[-2][1], price_lows[-1][1], mfi_lows[-2][1], mfi_lows[-1][1], strong_bullish_divergence)

                # Hidden bullish divergence (price making higher lows but MFI making lower lows)
                # This is a trend continuation signal in uptrends
                if len(price_lows) >= 2 and len(mfi_lows) >= 2:
                    if (price_lows[-1][1] > price_lows[-2][1] and  # Higher price low
                        mfi_lows[-1][1] < mfi_lows[-2][1]):        # Lower MFI low
                        hidden_bullish_divergence = True
                        logger.debug("MFI Hidden Bullish Divergence detected (trend continuation)")

                # Check for bearish divergence (price making higher highs but MFI making lower highs)
                if len(price_highs) >= 2 and len(mfi_highs) >= 2:
                    # Sort by index (time)
                    price_highs.sort(key=lambda x: x[0])
                    mfi_highs.sort(key=lambda x: x[0])

                    # Check most recent highs for divergence
                    if (price_highs[-1][1] > price_highs[-2][1] and  # Higher price high
                        mfi_highs[-1][1] < mfi_highs[-2][1]):        # Lower MFI high
                        bearish_divergence = True

                        # Calculate divergence strength
                        price_increase = (price_highs[-1][1] - price_highs[-2][1]) / price_highs[-2][1]
                        mfi_decline = (mfi_highs[-2][1] - mfi_highs[-1][1]) / mfi_highs[-2][1]

                        # Strong divergence when price increases significantly but MFI decreases significantly
                        if price_increase > 0.015 and mfi_decline > 0.08:  # Adjusted thresholds
                            strong_bearish_divergence = True

                        logger.debug("MFI Bearish Divergence detected: price high=%.2f->%.2f, MFI high=%.2f->%.2f (strong=%s)",
                                   price_highs[-2][1], price_highs[-1][1], mfi_highs[-2][1], mfi_highs[-1][1], strong_bearish_divergence)

                # Hidden bearish divergence (price making lower highs but MFI making higher highs)
                # This is a trend continuation signal in downtrends
                if len(price_highs) >= 2 and len(mfi_highs) >= 2:
                    if (price_highs[-1][1] < price_highs[-2][1] and  # Lower price high
                        mfi_highs[-1][1] > mfi_highs[-2][1]):        # Higher MFI high
                        hidden_bearish_divergence = True
                        logger.debug("MFI Hidden Bearish Divergence detected (trend continuation)")

        # Analyze price action for confirmation
        price_confirms_bullish = False
        price_confirms_bearish = False
        strong_bullish_price_action = False
        strong_bearish_price_action = False
        price_action_breakout = False
        price_action_breakdown = False

        if len(df) >= 3:
            # Get recent price data
            recent_prices = df['Close'].iloc[-3:].values

            # Basic price confirmation
            price_confirms_bullish = recent_prices[-1] > recent_prices[-2]
            price_confirms_bearish = recent_prices[-1] < recent_prices[-2]

            # Calculate trend strength for stronger confirmation
            if len(df) >= 5:
                # Calculate price momentum over 3 bars
                three_bar_momentum = (recent_prices[-1] - recent_prices[-3]) / recent_prices[-3]

                # Strong price action needs meaningful percentage moves
                strong_bullish_price_action = three_bar_momentum > 0.005  # 0.5% move
                strong_bearish_price_action = three_bar_momentum < -0.005  # 0.5% move

                # Add breakout/breakdown detection
                if len(df) >= 20:
                    # Check for price breakout above recent high
                    recent_range_high = df['High'].iloc[-20:-1].max()
                    recent_range_low = df['Low'].iloc[-20:-1].min()

                    # Breakout if price closes above recent range high with volume
                    if df['Close'].iloc[-1] > recent_range_high * 0.998:  # Allow for small buffer
                        price_action_breakout = True
                        logger.debug("Price breakout detected above %.2f", recent_range_high)

                    # Breakdown if price closes below recent range low with volume
                    if df['Close'].iloc[-1] < recent_range_low * 1.002:  # Allow for small buffer
                        price_action_breakdown = True
                        logger.debug("Price breakdown detected below %.2f", recent_range_low)

        # Volume confirmation
        volume_increasing = False
        high_volume = False
        volume_climax = False
        volume_breakout = False

        if 'Volume' in df.columns and len(df) >= 5:
            recent_volume = df['Volume'].iloc[-1]
            avg_volume = df['Volume'].iloc[-5:-1].mean()

            if not np.isnan(recent_volume) and not np.isnan(avg_volume) and avg_volume > 0:
                volume_ratio = recent_volume / avg_volume
                volume_increasing = volume_ratio > 1.05  # 5% above average
                high_volume = volume_ratio > 1.3  # 30% above average
                volume_climax = volume_ratio > 2.0  # Volume spike
                volume_breakout = high_volume and (price_action_breakout or price_action_breakdown)

                logger.debug("Volume confirmation: ratio=%.2f, increasing=%s, high=%s, climax=%s, breakout=%s",
                           volume_ratio, volume_increasing, high_volume, volume_climax, volume_breakout)

        # Check trend context using moving averages
        trend_is_up = False
        trend_is_down = False
        strong_trend = False
        pullback_in_uptrend = False
        bounce_in_downtrend = False

        if 'SMA_short' in df.columns and 'SMA_long' in df.columns:
            short_ma = df['SMA_short'].iloc[-1]
            long_ma = df['SMA_long'].iloc[-1]

            if not np.isnan(short_ma) and not np.isnan(long_ma) and long_ma > 0:
                # Basic trend direction
                trend_is_up = short_ma > long_ma
                trend_is_down = short_ma < long_ma

                # Calculate trend strength as percentage difference
                trend_strength = abs(short_ma - long_ma) / long_ma
                strong_trend = trend_strength > 0.01  # 1% difference indicates trend

                # Detect pullbacks and bounces for better entries
                if trend_is_up and len(df) >= 3:
                    # Pullback in uptrend: price below short MA but above long MA
                    pullback_in_uptrend = (df['Close'].iloc[-1] < short_ma and
                                          df['Close'].iloc[-1] > long_ma and
                                          df['Close'].iloc[-1] > df['Close'].iloc[-2])

                if trend_is_down and len(df) >= 3:
                    # Bounce in downtrend: price above short MA but below long MA
                    bounce_in_downtrend = (df['Close'].iloc[-1] > short_ma and
                                          df['Close'].iloc[-1] < long_ma and
                                          df['Close'].iloc[-1] < df['Close'].iloc[-2])

                logger.debug("Trend context: up=%s, down=%s, strength=%.2f%%, strong=%s, pullback=%s, bounce=%s",
                           trend_is_up, trend_is_down, trend_strength * 100, strong_trend,
                           pullback_in_uptrend, bounce_in_downtrend)

        # Generate final signals with improved weighting approach
        # =========== BUY SIGNALS =============
        # Special optimized TQQQ buy logic based on successful backtest
        if symbol == 'TQQQ':
            # Strong buy conditions specifically for TQQQ
            tqqq_strong_buy = (
                (mfi_turning_up and price_confirms_bullish and high_volume) or
                (latest_mfi < 40 and mfi_forming_higher_low and price_confirms_bullish) or
                (latest_mfi < 35 and price_confirms_bullish and volume_increasing) or
                (strong_bullish_divergence) or
                (bullish_divergence and high_volume)
            )

            # Medium buy conditions for TQQQ
            tqqq_medium_buy = (
                (mfi_is_oversold and price_confirms_bullish) or
                (latest_mfi < 45 and strong_bullish_price_action) or
                (latest_mfi < 50 and price_action_breakout and high_volume) or
                (pullback_in_uptrend and latest_mfi < 45 and price_confirms_bullish)
            )

            # Final buy signal for TQQQ
            buy_signal = tqqq_strong_buy or (tqqq_medium_buy and (trend_is_up or high_volume))

            # Buy quality score for TQQQ
            buy_quality = 1.0  # Base quality
            if tqqq_strong_buy and (trend_is_up or high_volume):
                buy_quality = 1.6  # Higher quality for TQQQ signals
            elif tqqq_strong_buy or (tqqq_medium_buy and trend_is_up and high_volume):
                buy_quality = 1.4
            elif tqqq_medium_buy:
                buy_quality = 1.2

            # Special TQQQ sell logic based on successful backtest
            # We want to be more conservative with sells to let winners run
            tqqq_strong_sell = (
                (mfi_is_overbought and strong_reversal_down and high_volume) or
                (strong_bearish_divergence and volume_climax) or
                (bearish_divergence and strong_bearish_price_action and volume_climax)
            )

            tqqq_medium_sell = (
                (mfi_is_overbought and mfi_turning_down and price_confirms_bearish) or
                (mfi_is_overbought and price_action_breakdown) or
                (mfi_double_top and price_confirms_bearish)
            )

            # More conservative sell signal for TQQQ
            if trend_is_up:
                # In uptrend, only exit on very strong signals
                sell_signal = tqqq_strong_sell and price_confirms_bearish and volume_climax
            else:
                # In downtrend, can be less strict
                sell_signal = (tqqq_strong_sell and price_confirms_bearish) or (tqqq_medium_sell and price_confirms_bearish and high_volume and trend_is_down)

            # Sell quality for TQQQ
            sell_quality = 1.0
            if tqqq_strong_sell and volume_climax:
                sell_quality = 1.6
            elif tqqq_strong_sell or (tqqq_medium_sell and trend_is_down and high_volume):
                sell_quality = 1.4
            elif tqqq_medium_sell and trend_is_down:
                sell_quality = 1.2

        else:
            # Standard logic for other symbols
            # Strong buy conditions - enhanced with new pattern detection
            strong_buy_conditions = (
                (mfi_is_oversold and strong_reversal_up) or
                strong_bullish_divergence or
                (bullish_divergence and strong_bullish_price_action and high_volume) or
                (recovery_from_oversold and price_confirms_bullish) or
                # New pattern-based conditions
                (mfi_double_bottom and price_confirms_bullish) or
                (mfi_forming_higher_low and trend_is_up and strong_bullish_price_action)
            )

            # Medium buy conditions - need confirmation
            medium_buy_conditions = (
                (mfi_is_oversold and mfi_turning_up and price_confirms_bullish) or
                (bullish_divergence and price_confirms_bullish) or
                (mfi_is_oversold and strong_bullish_price_action) or
                (recovery_from_oversold) or
                # New pattern-based conditions
                (mfi_forming_higher_low and price_confirms_bullish) or
                (hidden_bullish_divergence and trend_is_up) or
                (pullback_in_uptrend and latest_mfi < 40 and price_confirms_bullish) or
                # If MFI was recently below oversold (within 3 points) and is rising
                ((latest_mfi <= mfi_oversold_level + 3) and latest_mfi > df['MFI'].iloc[-2] and price_confirms_bullish)
            )

            # Generate final buy signal with appropriate combinations
            # In uptrends, we can be less strict on buy conditions
            if trend_is_up:
                buy_signal = (
                    # Strong conditions need minimal confirmation
                    (strong_buy_conditions) or
                    # Medium conditions need price confirmation
                    (medium_buy_conditions and price_confirms_bullish)
                )
            else:
                # In sideways or downtrends, require stronger confirmation
                buy_signal = (
                    # Strong conditions need price confirmation
                    (strong_buy_conditions and price_confirms_bullish) or
                    # Medium conditions need multiple confirmations
                    (medium_buy_conditions and price_confirms_bullish and (volume_increasing or high_volume))
                )

            # Provide a quality score for weighted strategy combination
            buy_quality = 1.0  # Base quality
            if strong_buy_conditions and high_volume:
                buy_quality = 1.5  # Highest quality
            elif strong_buy_conditions or (medium_buy_conditions and trend_is_up and high_volume):
                buy_quality = 1.3  # Medium-high quality
            elif medium_buy_conditions and trend_is_up:
                buy_quality = 1.2  # Medium quality

            # =========== SELL SIGNALS =============
            # Strong sell conditions - more cautious to avoid premature exits
            strong_sell_conditions = (
                (mfi_is_overbought and strong_reversal_down) or
                strong_bearish_divergence or
                (bearish_divergence and strong_bearish_price_action and high_volume) or
                # New pattern-based conditions
                (mfi_double_top and price_confirms_bearish) or
                (mfi_forming_lower_high and trend_is_down and strong_bearish_price_action)
            )

            # Medium sell conditions
            medium_sell_conditions = (
                (mfi_is_overbought and mfi_turning_down and price_confirms_bearish) or
                (bearish_divergence and price_confirms_bearish) or
                # New pattern-based conditions
                (mfi_forming_lower_high and price_confirms_bearish) or
                (hidden_bearish_divergence and trend_is_down) or
                (bounce_in_downtrend and latest_mfi > 60 and price_confirms_bearish)
            )

            # Generate final sell signal - more careful to avoid premature exits in uptrends
            if trend_is_up and not strong_bearish_price_action:
                # In uptrends, only use strongest sells
                sell_signal = strong_sell_conditions and price_confirms_bearish and high_volume
            else:
                # In downtrends or when showing clear price weakness
                sell_signal = (
                    (strong_sell_conditions and price_confirms_bearish) or
                    (medium_sell_conditions and price_confirms_bearish and (trend_is_down or high_volume))
                )

            # Provide a quality score for weighted strategy combination
            sell_quality = 1.0  # Base quality
            if strong_sell_conditions and high_volume:
                sell_quality = 1.5  # Highest quality
            elif strong_sell_conditions or (medium_sell_conditions and trend_is_down and high_volume):
                sell_quality = 1.3  # Medium-high quality
            elif medium_sell_conditions and trend_is_down:
                sell_quality = 1.2  # Medium quality

        # Create return structure with quality metrics
        all_signals = {'buy': buy_signal, 'sell': sell_signal}
        if buy_signal:
            all_signals['buy_quality'] = buy_quality
        if sell_signal:
            all_signals['sell_quality'] = sell_quality

        # Log detailed signal components with additional debug info
        if buy_signal or sell_signal:
            logger.debug(
                "MFI signal analysis for %s: oversold=%s, overbought=%s, turning_up=%s, turning_down=%s, "
                "higher_low=%s, lower_high=%s, double_bottom=%s, double_top=%s, "
                "recovery_from_oversold=%s, divergence_bull=%s, divergence_bear=%s, strong_bull_div=%s, "
                "strong_bear_div=%s, hidden_bull_div=%s, hidden_bear_div=%s, "
                "price_bull=%s, price_bear=%s, breakout=%s, breakdown=%s, "
                "volume_increasing=%s, high_volume=%s, volume_climax=%s, "
                "trend_up=%s, trend_down=%s, pullback=%s, bounce=%s, "
                "SIGNAL=%s (quality=%.1f)",
                symbol,
                mfi_is_oversold, mfi_is_overbought, mfi_turning_up, mfi_turning_down,
                mfi_forming_higher_low, mfi_forming_lower_high, mfi_double_bottom, mfi_double_top,
                recovery_from_oversold,
                bullish_divergence, bearish_divergence, strong_bullish_divergence, strong_bearish_divergence,
                hidden_bullish_divergence, hidden_bearish_divergence,
                price_confirms_bullish, price_confirms_bearish, price_action_breakout, price_action_breakdown,
                volume_increasing, high_volume, volume_climax,
                trend_is_up, trend_is_down, pullback_in_uptrend, bounce_in_downtrend,
                "BUY" if buy_signal else ("SELL" if sell_signal else "NONE"),
                buy_quality if buy_signal else (sell_quality if sell_signal else 0.0)
            )

        return buy_signal, sell_signal


class VWAPStrategy(BaseStrategy):
    """Trading strategy based on Volume Weighted Average Price (VWAP)."""
    def generate_signals(self, df: pd.DataFrame, symbol: str = None) -> Tuple[bool, bool]:
        """Generate signals based on price crossing VWAP deviation bands with multi-timeframe analysis."""
        if (not self.config.USE_VWAP or df.empty or 'VWAP' not in df.columns or
                'Close' not in df.columns or len(df) < 20):
            return False, False

        latest_close = df['Close'].iloc[-1]
        prev_close = df['Close'].iloc[-2]
        latest_vwap = df['VWAP'].iloc[-1]

        # Use symbol-specific VWAP deviation percentage if available
        if symbol:
            deviation = self.config.get_symbol_param(symbol, 'VWAP_DEVIATION_PCT', self.config.VWAP_DEVIATION_PCT)
        else:
            deviation = self.config.VWAP_DEVIATION_PCT

        if np.isnan(latest_close) or np.isnan(prev_close) or np.isnan(latest_vwap):
            return False, False

        # Calculate multiple VWAP bands for different decision points
        vwap_upper_band = latest_vwap * (1 + deviation)
        vwap_lower_band = latest_vwap * (1 - deviation)

        # Tighter bands for mean reversion signals
        vwap_inner_upper = latest_vwap * (1 + deviation * 0.5)
        vwap_inner_lower = latest_vwap * (1 - deviation * 0.5)

        # Wider bands for extended moves
        vwap_outer_upper = latest_vwap * (1 + deviation * 2.0)
        vwap_outer_lower = latest_vwap * (1 - deviation * 2.0)

        # Multi-timeframe analysis - create a 5-minute VWAP approximation
        # by resampling the 1-minute data we already have
        multi_timeframe_confirmation = False
        higher_tf_trend_up = False
        higher_tf_trend_down = False

        try:
            if len(df) >= 20:  # Need sufficient data for resampling
                # Create 5-minute VWAP using simple moving average of price * volume
                price_volume = df['Close'] * df['Volume']
                volume_sum = df['Volume'].rolling(window=5).sum()
                vwap_5min = price_volume.rolling(window=5).sum() / volume_sum

                # Get the 5-min VWAP trend
                vwap_5min_trend_up = vwap_5min.iloc[-1] > vwap_5min.iloc[-6]
                vwap_5min_trend_down = vwap_5min.iloc[-1] < vwap_5min.iloc[-6]

                # Check if 1-min and 5-min VWAP trends align
                vwap_1min_trend_up = df['VWAP'].iloc[-1] > df['VWAP'].iloc[-6]
                vwap_1min_trend_down = df['VWAP'].iloc[-1] < df['VWAP'].iloc[-6]

                # Multi-timeframe confirmation occurs when both timeframes agree
                higher_tf_trend_up = vwap_5min_trend_up
                higher_tf_trend_down = vwap_5min_trend_down

                # If trends align, it's a stronger signal
                multi_timeframe_confirmation = (vwap_1min_trend_up and vwap_5min_trend_up) or \
                                               (vwap_1min_trend_down and vwap_5min_trend_down)

                logger.debug("Multi-timeframe VWAP analysis: 1min trend up: %s, down: %s, 5min trend up: %s, down: %s, confirmation: %s",
                            vwap_1min_trend_up, vwap_1min_trend_down,
                            vwap_5min_trend_up, vwap_5min_trend_down,
                            multi_timeframe_confirmation)
        except Exception as e:
            logger.debug("Error calculating multi-timeframe VWAP: %s", e)
            # Continue with single timeframe analysis if multi-timeframe fails

        # Volume analysis for stronger confirmation
        volume_increasing = False
        high_volume = False

        if 'Volume' in df.columns and len(df) >= 5:
            current_volume = df['Volume'].iloc[-1]
            avg_volume = df['Volume'].iloc[-6:-2].mean()  # Average of previous few bars

            # Volume should be increasing and above average for stronger signals
            volume_increasing = current_volume > df['Volume'].iloc[-2]
            high_volume = current_volume > avg_volume * 1.2  # 20% above average

            logger.debug("Volume analysis: current=%s, avg=%s, increasing=%s, high=%s",
                       current_volume, avg_volume, volume_increasing, high_volume)

        # Traditional VWAP crossover signals - improved with volume context
        traditional_buy = (prev_close < vwap_lower_band and latest_close > vwap_lower_band) and \
                          (high_volume or volume_increasing)  # Add volume confirmation

        traditional_sell = (prev_close > vwap_upper_band and latest_close < vwap_upper_band) and \
                           (high_volume or volume_increasing)  # Add volume confirmation

        # Mean reversion signals - price extended from VWAP and starting to return
        mean_reversion_buy = False
        mean_reversion_sell = False

        if len(df) >= 5:  # Need a few bars to detect reversal
            # For buy: price was well below VWAP and is now moving back toward it
            recent_lows = df['Low'].iloc[-5:].min()

            # Improved reversal detection with stronger confirmation
            consecutive_higher_closes = df['Close'].iloc[-1] > df['Close'].iloc[-2] > df['Close'].iloc[-3]

            if (recent_lows < vwap_outer_lower and
                consecutive_higher_closes and  # More strict - require 3 consecutive higher closes
                latest_close < latest_vwap and  # Still below VWAP (heading toward it)
                (high_volume or volume_increasing)):  # Volume confirmation

                mean_reversion_buy = True
                logger.debug("VWAP mean reversion buy signal: price bouncing from extended low with increased volume")

            # For sell: price was well above VWAP and is now moving back toward it
            recent_highs = df['High'].iloc[-5:].max()

            # Improved reversal detection with stronger confirmation
            consecutive_lower_closes = df['Close'].iloc[-1] < df['Close'].iloc[-2] < df['Close'].iloc[-3]

            if (recent_highs > vwap_outer_upper and
                consecutive_lower_closes and  # More strict - require 3 consecutive lower closes
                latest_close > latest_vwap and  # Still above VWAP (heading toward it)
                (high_volume or volume_increasing)):  # Volume confirmation

                mean_reversion_sell = True
                logger.debug("VWAP mean reversion sell signal: price falling from extended high with increased volume")

        # Enhanced buy signal with improved momentum conditions
        confirm_above_vwap = latest_close > latest_vwap
        confirm_below_vwap = latest_close < latest_vwap

        # Calculate price momentum over different time periods
        momentum_periods = [3, 5, 10] if len(df) >= 10 else [3, 5] if len(df) >= 5 else [3]
        momentum_values = {}

        for period in momentum_periods:
            if len(df) >= period:
                momentum_values[period] = (latest_close - df['Close'].iloc[-period]) / df['Close'].iloc[-period]

        # Short-term and medium-term momentum
        short_momentum = momentum_values.get(3, 0)
        medium_momentum = momentum_values.get(10, 0)

        # Momentum with respect to VWAP
        price_position = (latest_close - latest_vwap) / latest_vwap  # Relative position to VWAP
        is_near_vwap = abs(price_position) < 0.005  # Within 0.5% of VWAP

        # Calculate momentum rate of change for acceleration/deceleration
        momentum_accelerating = False
        momentum_decelerating = False

        if len(df) >= 5 and 'Close' in df.columns:
            # Calculate momentum for two consecutive periods
            momentum_t1 = (df['Close'].iloc[-1] - df['Close'].iloc[-3]) / df['Close'].iloc[-3]
            momentum_t0 = (df['Close'].iloc[-3] - df['Close'].iloc[-5]) / df['Close'].iloc[-5]

            # Check if momentum is accelerating or decelerating
            momentum_delta = momentum_t1 - momentum_t0
            momentum_accelerating = momentum_delta > 0.001  # Positive acceleration
            momentum_decelerating = momentum_delta < -0.001  # Negative acceleration (deceleration)

        # New momentum signals with improved conditions
        momentum_buy_conditions = [
            # Condition 1: Near VWAP and moving up with acceleration
            is_near_vwap and short_momentum > 0.001 and momentum_accelerating and confirm_above_vwap,

            # Condition 2: Moving back toward VWAP from below with strong momentum
            latest_close > vwap_inner_lower and confirm_below_vwap and short_momentum > 0.002 and medium_momentum < 0,

            # Condition 3: Fresh move above VWAP with increasing momentum and volume
            prev_close < latest_vwap and confirm_above_vwap and short_momentum > 0.002 and volume_increasing
        ]

        momentum_buy = any(momentum_buy_conditions) and higher_tf_trend_up

        momentum_sell_conditions = [
            # Condition 1: Near VWAP and moving down with acceleration
            is_near_vwap and short_momentum < -0.001 and momentum_decelerating and confirm_below_vwap,

            # Condition 2: Moving back toward VWAP from above with strong momentum
            latest_close < vwap_inner_upper and confirm_above_vwap and short_momentum < -0.002 and medium_momentum > 0,

            # Condition 3: Fresh move below VWAP with increasing downward momentum and volume
            prev_close > latest_vwap and confirm_below_vwap and short_momentum < -0.002 and volume_increasing
        ]

        momentum_sell = any(momentum_sell_conditions) and higher_tf_trend_down

        # Check for support/resistance at VWAP with improved detection
        vwap_acting_as_support = False
        vwap_acting_as_resistance = False
        strong_support = False
        strong_resistance = False

        if len(df) >= 10:
            # Check if price has recently bounced off VWAP multiple times
            support_touches = 0
            strong_bounces = 0

            for i in range(-10, -1):
                # Look for cases where price touched VWAP and closed above it
                if (df['Low'].iloc[i] <= latest_vwap * 1.005 and
                    df['Low'].iloc[i] >= latest_vwap * 0.995 and
                    df['Close'].iloc[i] > latest_vwap):
                    support_touches += 1

                    # Check if it was a strong bounce (closed significantly higher)
                    if df['Close'].iloc[i] > df['Open'].iloc[i] * 1.003:  # 0.3% bounce
                        strong_bounces += 1

            vwap_acting_as_support = support_touches >= 2
            strong_support = strong_bounces >= 1 and vwap_acting_as_support

            # Check if price has recently been rejected at VWAP multiple times
            resistance_touches = 0
            strong_rejections = 0

            for i in range(-10, -1):
                # Look for cases where price touched VWAP and closed below it
                if (df['High'].iloc[i] >= latest_vwap * 0.995 and
                    df['High'].iloc[i] <= latest_vwap * 1.005 and
                    df['Close'].iloc[i] < latest_vwap):
                    resistance_touches += 1

                    # Check if it was a strong rejection (closed significantly lower)
                    if df['Close'].iloc[i] < df['Open'].iloc[i] * 0.997:  # 0.3% drop
                        strong_rejections += 1

            vwap_acting_as_resistance = resistance_touches >= 2
            strong_resistance = strong_rejections >= 1 and vwap_acting_as_resistance

        # Trend context for better decision making - improved with momentum
        in_uptrend = False
        in_downtrend = False
        strong_uptrend = False
        strong_downtrend = False

        if 'SMA_short' in df.columns and 'SMA_long' in df.columns:
            sma_short = df['SMA_short'].iloc[-1]
            sma_long = df['SMA_long'].iloc[-1]

            if not (np.isnan(sma_short) or np.isnan(sma_long)) and sma_long > 0:
                # Basic trend detection
                in_uptrend = sma_short > sma_long
                in_downtrend = sma_short < sma_long

                # Calculate trend strength
                trend_strength = abs(sma_short - sma_long) / sma_long

                # Strong trend requires both MA alignment and recent momentum
                strong_uptrend = in_uptrend and trend_strength > 0.01 and short_momentum > 0
                strong_downtrend = in_downtrend and trend_strength > 0.01 and short_momentum < 0

                logger.debug("Trend analysis: up=%s (strong=%s), down=%s (strong=%s), strength=%.2f%%",
                          in_uptrend, strong_uptrend, in_downtrend, strong_downtrend, trend_strength * 100)

        # Combine all signal types for final decision with appropriate weights for buy signals
        buy_signal_components = {
            'traditional_crossover': traditional_buy and confirm_above_vwap and short_momentum > 0,
            'momentum_at_vwap': momentum_buy and multi_timeframe_confirmation,
            'mean_reversion': mean_reversion_buy and in_uptrend,
            'support_bounce': vwap_acting_as_support and short_momentum > 0 and strong_uptrend,
            'strong_support': strong_support and higher_tf_trend_up and volume_increasing
        }

        # At least one component must be True, but we prioritize certain combinations
        buy_signal = (
            # Strong signals - any of these alone is sufficient
            (buy_signal_components['momentum_at_vwap'] and high_volume) or
            (buy_signal_components['strong_support'] and in_uptrend) or

            # Moderate signals - need confirmation
            (buy_signal_components['traditional_crossover'] and (higher_tf_trend_up or volume_increasing)) or
            (buy_signal_components['mean_reversion'] and multi_timeframe_confirmation) or

            # Weaker signals - need multiple confirmations
            (buy_signal_components['support_bounce'] and higher_tf_trend_up and volume_increasing)
        )

        # Combine all signal types for final decision with appropriate weights for sell signals
        # More conservative to avoid premature exits
        sell_signal_components = {
            'traditional_crossover': traditional_sell and confirm_below_vwap and short_momentum < 0,
            'momentum_at_vwap': momentum_sell and multi_timeframe_confirmation,
            'mean_reversion': mean_reversion_sell and in_downtrend,
            'resistance_rejection': vwap_acting_as_resistance and short_momentum < 0 and strong_downtrend,
            'strong_resistance': strong_resistance and higher_tf_trend_down and volume_increasing
        }

        # More strict conditions for sell signals to avoid premature exits
        sell_signal = (
            # Strong signals - need trend confirmation to avoid premature exits
            (sell_signal_components['strong_resistance'] and in_downtrend and high_volume) or

            # Moderate signals - need multiple confirmations
            (sell_signal_components['momentum_at_vwap'] and higher_tf_trend_down and volume_increasing) or
            (sell_signal_components['traditional_crossover'] and in_downtrend and multi_timeframe_confirmation) or

            # Mean reversion only valid in clear downtrends with volume
            (sell_signal_components['mean_reversion'] and strong_downtrend and high_volume)
        )

        # In uptrends, make sell signals even more restrictive
        if in_uptrend and not strong_downtrend:
            # In uptrends, only exit on very clear bearish reversals
            sell_signal = sell_signal and higher_tf_trend_down and high_volume

        # In ETFs like TQQQ and SQQQ, we need even stronger confirmation
        if symbol and symbol in ['TQQQ', 'SQQQ', 'SPXL', 'SPXS', 'UPRO', 'SPXU']:
            # Leveraged ETFs need stronger confirmation of trend changes
            if buy_signal and in_downtrend:
                # In downtrend, only buy on strong reversal signals
                buy_signal = buy_signal and high_volume and momentum_accelerating

            if sell_signal and in_uptrend:
                # In uptrend, only sell on very strong reversal signals
                sell_signal = sell_signal and high_volume and momentum_decelerating and multi_timeframe_confirmation

        # Log signal details for debugging
        if buy_signal or sell_signal:
            active_buy_components = [k for k, v in buy_signal_components.items() if v]
            active_sell_components = [k for k, v in sell_signal_components.items() if v]

            logger.debug("VWAP %s signal for %s: buy components=%s, sell components=%s (MTF confirm: %s, trend: %s)",
                       "BUY" if buy_signal else ("SELL" if sell_signal else "NONE"),
                       symbol,
                       active_buy_components if buy_signal else "N/A",
                       active_sell_components if sell_signal else "N/A",
                       multi_timeframe_confirmation,
                       "up" if in_uptrend else "down" if in_downtrend else "neutral")

        return buy_signal, sell_signal


class StrategyManager:
    """Manages multiple trading strategies and combines their signals."""
    def __init__(self, config: TradingConfig):
        self.config = config
        self.strategies: Dict[str, BaseStrategy] = {}
        self._initialize_strategies()
        # Add signal counters for tracking purposes
        self.signal_stats = {symbol: {'buy': 0, 'sell': 0, 'strategy_counts': {}} for symbol in config.SYMBOLS}

    def _initialize_strategies(self):
        """Initializes strategy instances based on configuration."""
        self.strategies['RSIStrategy'] = RSIStrategy(self.config)
        logger.info("Initialized RSI Strategy.")

        if self.config.USE_MFI:
            self.strategies['MFIStrategy'] = MFIStrategy(self.config)
            logger.info("Initialized MFI Strategy.")
        if self.config.USE_VWAP:
            self.strategies['VWAPStrategy'] = VWAPStrategy(self.config)
            logger.info("Initialized VWAP Strategy.")

    def generate_signals(self, df: pd.DataFrame, symbol: str) -> Dict[str, Dict[str, bool]]:
        """Generate signals from all active strategies.

        Args:
            df: DataFrame with price data and indicators.
            symbol: The trading symbol being evaluated.

        Returns:
            Dictionary mapping strategy name to its buy/sell signals.
        """
        all_signals: Dict[str, Dict[str, bool]] = {}

        # Initialize strategy counts for this symbol if they don't exist
        if symbol not in self.signal_stats:
            self.signal_stats[symbol] = {'buy': 0, 'sell': 0, 'strategy_counts': {}}

        if 'strategy_counts' not in self.signal_stats[symbol]:
            self.signal_stats[symbol]['strategy_counts'] = {}

        for name, strategy in self.strategies.items():
            try:
                buy, sell = strategy.generate_signals(df, symbol)
                all_signals[name] = {'buy': buy, 'sell': sell}

                # Track signals by strategy and symbol
                if name not in self.signal_stats[symbol]['strategy_counts']:
                    self.signal_stats[symbol]['strategy_counts'][name] = {'buy': 0, 'sell': 0}

                if buy:
                    self.signal_stats[symbol]['strategy_counts'][name]['buy'] += 1
                if sell:
                    self.signal_stats[symbol]['strategy_counts'][name]['sell'] += 1

            except (ValueError, KeyError, TypeError) as e:
                logger.error("Error generating signals for strategy %s: %s", name, e)
                all_signals[name] = {'buy': False, 'sell': False}
            except Exception as e:
                logger.exception("Unexpected error generating signals for strategy %s: %s", name, e)
                raise

        return all_signals

    def get_combined_signals(self, df: pd.DataFrame, symbol: str) -> Tuple[bool, bool]:
        """Combine signals from multiple strategies using a weighted scoring system.

        Args:
            df: DataFrame with price and indicator data
            symbol: Trading symbol

        Returns:
            Tuple of (buy_signal, sell_signal)
        """
        all_signals = self.generate_signals(df, symbol)

        if not all_signals:
            return False, False

        # Signal scores and weights
        buy_score = 0.0
        sell_score = 0.0
        signal_counts = {'buy': 0, 'sell': 0}

        # Base weights for different strategies - updated with optimized values
        weights = {
            'RSIStrategy': 1.2,    # Increased RSI weight for more weight on momentum
            'MFIStrategy': 1.0,    # Standard weight for volume-price momentum
            'VWAPStrategy': 1.3,   # Higher weight for price-volume relationship
        }

        # Check if this is a highly volatile symbol
        high_volatility_symbols = ['TQQQ', 'SQQQ', 'SPXL', 'SPXS', 'UPRO', 'SPXU', 'TNA', 'TZA']
        is_high_volatility = symbol in high_volatility_symbols
        is_forex = '=' in symbol  # Simple check for forex symbols like 'GBPUSD=X'

        # Get market conditions to adjust weights
        market_conditions = self._get_market_conditions(df)

        # Get price trend analysis
        price_trend = self._analyze_price_trend(df)

        # Analyze volume patterns
        volume_pattern = self._analyze_volume_pattern(df) if 'Volume' in df.columns else {}

        # Adjust weights based on symbol type
        if is_high_volatility:
            # For leveraged ETFs, give more weight to trend-following strategies
            weights['VWAPStrategy'] *= 1.3
            # In volatile markets with leveraged ETFs, be more cautious with oscillator signals
            if market_conditions.get('is_volatile', False):
                weights['RSIStrategy'] *= 0.8
                weights['MFIStrategy'] *= 0.8
        elif is_forex:
            # For forex, give more weight to oscillator strategies
            weights['RSIStrategy'] *= 1.3
            weights['MFIStrategy'] *= 1.3
            weights['VWAPStrategy'] *= 0.7

        # Adjust weights based on market conditions
        if market_conditions.get('is_trending', False):
            # In trending markets, give more weight to trend-following strategies
            weights['VWAPStrategy'] *= 1.4

            if market_conditions.get('trend_direction') == 'up':
                # In uptrends, reduce weight of oversold signals
                for strat in ['RSIStrategy', 'MFIStrategy']:
                    if 'buy' in all_signals.get(strat, {}):
                        all_signals[strat]['buy_quality'] = all_signals[strat].get('buy_quality', 1.0) * 0.8
            elif market_conditions.get('trend_direction') == 'down':
                # In downtrends, reduce weight of overbought signals
                for strat in ['RSIStrategy', 'MFIStrategy']:
                    if 'sell' in all_signals.get(strat, {}):
                        all_signals[strat]['sell_quality'] = all_signals[strat].get('sell_quality', 1.0) * 0.8

        # Adjust further for choppy/volatile markets
        if market_conditions.get('is_volatile', False) and not market_conditions.get('is_trending', False):
            # In volatile but non-trending markets, give more weight to mean-reversion strategies
            weights['RSIStrategy'] *= 1.4
            weights['MFIStrategy'] *= 1.4
            # And reduce weight of trend following in choppy markets
            weights['VWAPStrategy'] *= 0.7

        # Enhance with price action pattern recognition
        if price_trend.get('strong_bullish_pattern', False):
            buy_score += 0.5  # Add bonus for strong bullish patterns
        if price_trend.get('strong_bearish_pattern', False):
            sell_score += 0.5  # Add bonus for strong bearish patterns

        # Add volume pattern analysis
        if volume_pattern.get('rising_volume_bullish', False):
            buy_score += 0.3  # Bonus for rising volume on bullish moves
        if volume_pattern.get('rising_volume_bearish', False):
            sell_score += 0.3  # Bonus for rising volume on bearish moves

        # Calculate the scores
        for strategy_name, signals in all_signals.items():
            # Get the base weight for this strategy
            base_weight = weights.get(strategy_name, 1.0)

            # Apply signal-specific quality factors, defaulting to 1.0 if not provided
            if signals.get('buy', False):
                signal_counts['buy'] += 1
                signal_quality = signals.get('buy_quality', 1.0)
                buy_score += base_weight * signal_quality

            if signals.get('sell', False):
                signal_counts['sell'] += 1
                signal_quality = signals.get('sell_quality', 1.0)
                sell_score += base_weight * signal_quality

        # Determine thresholds based on market conditions and configuration
        buy_threshold = 1.1  # Slightly higher than before to require stronger signals
        sell_threshold = 1.3  # Higher threshold for sell to avoid premature exits

        # Custom adjustments based on symbol
        if symbol in ['TQQQ', 'SQQQ']:
            # Make buy signals easier to trigger for these symbols
            buy_threshold = 1.0
            # But keep sell signals conservative to let winners run
            sell_threshold = 1.4

        # In choppy markets, require stronger signals
        if market_conditions.get('is_choppy', False):
            buy_threshold *= 1.2
            sell_threshold *= 1.4  # Even higher for sells in choppy markets

        # In strong trends, make it easier to get on board with the trend
        if market_conditions.get('trend_strength', 0) > 0.05:  # 5% trend strength
            if market_conditions.get('trend_direction') == 'up':
                buy_threshold *= 0.8  # Easier to buy in uptrends
            else:
                sell_threshold *= 0.9  # Easier to sell in downtrends

        # Symbol-specific adjustments
        if symbol in high_volatility_symbols:
            # Leveraged ETFs - require stronger sell signals
            sell_threshold *= 1.1
        elif is_forex:
            # Forex - require even stronger signals overall
            buy_threshold *= 1.2
            sell_threshold *= 1.3

        # Get minimum required signals based on configuration
        min_signals_required = max(1, self.config.get_symbol_param(
            symbol, 'MINIMUM_SIGNALS_REQUIRED', self.config.MINIMUM_SIGNALS_REQUIRED))

        # Generate final signals - normalize by requiring minimum signal count
        buy_signal = (buy_score >= buy_threshold and signal_counts['buy'] >= min_signals_required)

        # For sell signals, conditionally use indicator-based exit signals
        # Only if the configuration allows it
        use_indicator_exit = self.config.get_symbol_param(
            symbol, 'USE_INDICATOR_SELL_SIGNALS', self.config.USE_INDICATOR_SELL_SIGNALS)

        sell_signal = use_indicator_exit and (sell_score >= sell_threshold and signal_counts['sell'] >= min_signals_required)

        # Record the scores for logging/debugging
        self.signal_stats[symbol] = {
            'buy_score': buy_score,
            'sell_score': sell_score,
            'buy_threshold': buy_threshold,
            'sell_threshold': sell_threshold,
            'buy_signals': signal_counts['buy'],
            'sell_signals': signal_counts['sell'],
            'result': 'BUY' if buy_signal else ('SELL' if sell_signal else 'NONE')
        }

        return buy_signal, sell_signal

    def _get_market_conditions(self, df: pd.DataFrame) -> dict:
        """Analyze market conditions based on recent price action.

        Args:
            df: DataFrame with price and indicator data

        Returns:
            dict: Market condition flags
        """
        conditions = {
            'is_trending': False,
            'is_volatile': False,
            'is_choppy': False,
            'trend_direction': 'neutral',
            'trend_strength': 0.0
        }

        # Need sufficient data
        if len(df) < 20:
            return conditions

        # Detect trending market using moving averages
        if 'SMA_short' in df.columns and 'SMA_long' in df.columns:
            sma_short = df['SMA_short'].iloc[-1]
            sma_long = df['SMA_long'].iloc[-1]

            if not (np.isnan(sma_short) or np.isnan(sma_long)) and sma_long > 0:
                ma_spread = (sma_short - sma_long) / sma_long

                # Determine trend direction and strength
                conditions['trend_strength'] = abs(ma_spread)
                conditions['is_trending'] = conditions['trend_strength'] > 0.01  # 1% spread indicates trend

                if ma_spread > 0.01:  # 1% spread upward
                    conditions['trend_direction'] = 'up'
                elif ma_spread < -0.01:  # 1% spread downward
                    conditions['trend_direction'] = 'down'

        # Check volatility using ATR
        if 'ATR' in df.columns:
            recent_atr = df['ATR'].iloc[-1]
            recent_price = df['Close'].iloc[-1]

            # ATR as percentage of price
            if recent_price > 0 and not np.isnan(recent_atr):
                rel_atr = recent_atr / recent_price
                conditions['is_volatile'] = rel_atr > 0.015  # 1.5% ATR is volatile

                # Choppy market: high volatility but not trending
                conditions['is_choppy'] = conditions['is_volatile'] and not conditions['is_trending']

        # Check for price behavior patterns
        if len(df) >= 10:
            # Get recent closes
            closes = df['Close'].iloc[-10:].values

            # Calculate consecutive up/down days
            up_days = 0
            down_days = 0
            max_consecutive = 0

            for i in range(1, len(closes)):
                if closes[i] > closes[i-1]:
                    up_days += 1
                    down_days = 0
                elif closes[i] < closes[i-1]:
                    down_days += 1
                    up_days = 0
                max_consecutive = max(max_consecutive, up_days, down_days)

            # Strong trend: 4+ consecutive days in same direction
            if max_consecutive >= 4:
                conditions['is_trending'] = True
                conditions['trend_strength'] = max(conditions['trend_strength'], 0.02)

            # Check for whipsaw pattern (alternating up/down days)
            alternating_count = 0
            for i in range(2, len(closes)):
                # Day is different direction than previous day
                if (closes[i] > closes[i-1] and closes[i-1] < closes[i-2]) or \
                   (closes[i] < closes[i-1] and closes[i-1] > closes[i-2]):
                    alternating_count += 1

            # High alternating pattern indicates choppy market
            if alternating_count >= 4:  # More than half of recent days alternating direction
                conditions['is_choppy'] = True
                conditions['trend_strength'] = 0.0  # No true trend in choppy market

        # Volume analysis for trend confirmation
        if 'Volume' in df.columns and len(df) >= 10:
            recent_volume = df['Volume'].iloc[-5:].mean()
            prior_volume = df['Volume'].iloc[-10:-5].mean()

            if recent_volume > 0 and prior_volume > 0:
                # Volume increasing in trend is stronger trend
                volume_increasing = recent_volume > prior_volume * 1.1  # 10% higher volume

                if conditions['is_trending'] and volume_increasing:
                    # Strengthen trend confidence with volume confirmation
                    conditions['trend_strength'] *= 1.2  # Boost trend strength by 20%

        logger.debug("Market conditions: trending=%s (%s, strength=%.2f%%), volatile=%s, choppy=%s",
                   conditions['is_trending'], conditions['trend_direction'],
                   conditions['trend_strength'] * 100,
                   conditions['is_volatile'], conditions['is_choppy'])

        return conditions

    def _analyze_price_trend(self, df: pd.DataFrame) -> dict:
        """Analyze price action patterns for enhanced signal generation.

        Args:
            df: DataFrame with price data

        Returns:
            dict: Price pattern indicators
        """
        results = {
            'strong_bullish_pattern': False,
            'strong_bearish_pattern': False,
            'bullish_engulfing': False,
            'bearish_engulfing': False,
            'bullish_momentum': False,
            'bearish_momentum': False
        }

        if len(df) < 4:
            return results

        # Check for bullish engulfing pattern
        if (df['Open'].iloc[-2] > df['Close'].iloc[-2] and  # Previous red candle
            df['Open'].iloc[-1] < df['Close'].iloc[-1] and  # Current green candle
            df['Open'].iloc[-1] <= df['Close'].iloc[-2] and  # Open below previous close
            df['Close'].iloc[-1] > df['Open'].iloc[-2]):    # Close above previous open
            results['bullish_engulfing'] = True

        # Check for bearish engulfing pattern
        if (df['Open'].iloc[-2] < df['Close'].iloc[-2] and  # Previous green candle
            df['Open'].iloc[-1] > df['Close'].iloc[-1] and  # Current red candle
            df['Open'].iloc[-1] >= df['Close'].iloc[-2] and  # Open above previous close
            df['Close'].iloc[-1] < df['Open'].iloc[-2]):    # Close below previous open
            results['bearish_engulfing'] = True

        # Check for strong bullish momentum - 3 consecutive higher closes
        if len(df) >= 4 and 'Close' in df.columns:
            # Check for 3 consecutive higher closes
            if (df['Close'].iloc[-1] > df['Close'].iloc[-2] >
                df['Close'].iloc[-3] > df['Close'].iloc[-4] and
                df['Close'].iloc[-1] > df['Open'].iloc[-1]):
                results['bullish_momentum'] = True

            # Check for 3 consecutive lower closes
            if (df['Close'].iloc[-1] < df['Close'].iloc[-2] <
                df['Close'].iloc[-3] < df['Close'].iloc[-4] and
                df['Close'].iloc[-1] < df['Open'].iloc[-1]):
                results['bearish_momentum'] = True

        # Identify stronger patterns by adding volume confirmation
        if 'Volume' in df.columns and len(df) >= 3:
            # For bullish engulfing with higher volume
            if results['bullish_engulfing'] and df['Volume'].iloc[-1] > df['Volume'].iloc[-2] * 1.3:
                results['strong_bullish_pattern'] = True

            # For bearish engulfing with higher volume
            if results['bearish_engulfing'] and df['Volume'].iloc[-1] > df['Volume'].iloc[-2] * 1.3:
                results['strong_bearish_pattern'] = True

            # For momentum patterns with volume confirmation
            if len(df) >= 5:
                # For bullish momentum with increasing volume
                if results['bullish_momentum'] and df['Volume'].iloc[-1] > df['Volume'].iloc[-5:-1].mean():
                    results['strong_bullish_pattern'] = True

                # For bearish momentum with increasing volume
                if results['bearish_momentum'] and df['Volume'].iloc[-1] > df['Volume'].iloc[-5:-1].mean():
                    results['strong_bearish_pattern'] = True

        return results

    def _analyze_volume_pattern(self, df: pd.DataFrame) -> dict:
        """Analyze volume patterns for confirmation of price moves.

        Args:
            df: DataFrame with price and volume data

        Returns:
            dict: Volume pattern indicators
        """
        results = {
            'rising_volume_bullish': False,
            'rising_volume_bearish': False,
            'high_volume_reversal': False,
            'volume_divergence': False
        }

        if 'Volume' not in df.columns or len(df) < 5:
            return results

        # Calculate average volume
        avg_volume = df['Volume'].iloc[-6:-1].mean()
        current_volume = df['Volume'].iloc[-1]

        # Rising volume on up day
        if (df['Close'].iloc[-1] > df['Open'].iloc[-1] and  # Up day
            current_volume > avg_volume * 1.2):  # Higher than average volume
            results['rising_volume_bullish'] = True

        # Rising volume on down day
        if (df['Close'].iloc[-1] < df['Open'].iloc[-1] and  # Down day
            current_volume > avg_volume * 1.2):  # Higher than average volume
            results['rising_volume_bearish'] = True

        # High volume potential reversal - much higher volume than recent bars
        if current_volume > avg_volume * 2.0:
            results['high_volume_reversal'] = True

        # Check for volume divergence - price making new high but volume declining
        if len(df) >= 10:
            recent_high = df['High'].iloc[-5:].max()
            previous_high = df['High'].iloc[-10:-5].max()
            recent_volume_avg = df['Volume'].iloc[-5:].mean()
            previous_volume_avg = df['Volume'].iloc[-10:-5].mean()

            # Bearish volume divergence - higher highs with lower volume
            if recent_high > previous_high and recent_volume_avg < previous_volume_avg:
                results['volume_divergence'] = True

        return results

    def apply_filters(self, df: pd.DataFrame, buy_signal: bool, sell_signal: bool, symbol: str) -> Tuple[bool, bool]:
        """Apply filters to the generated signals.

        Args:
            df: DataFrame with price data and indicators
            buy_signal: Whether there's a buy signal to validate
            sell_signal: Whether there's a sell signal to validate
            symbol: The trading symbol being evaluated

        Returns:
            Tuple (valid_buy, valid_sell) after applying filters
        """
        valid_buy = buy_signal
        valid_sell = sell_signal

        # Only apply filters to buy signals if we have one
        if buy_signal:
            # Use apply_all_filters from filters module
            if not apply_all_filters(df, self.config, symbol):
                logger.info("Buy signal for %s filtered out by quality filters", symbol)
                valid_buy = False

        return valid_buy, valid_sell

    def log_signal_stats(self) -> None:
        """Log the signal statistics for each symbol."""
        logger.info("=== Signal Statistics by Symbol ===")
        for symbol, stats in self.signal_stats.items():
            logger.info("Symbol: %s", symbol)
            logger.info("  Total Buy Signals: %d", stats['buy'])
            logger.info("  Total Sell Signals: %d", stats['sell'])

            if 'strategy_counts' in stats and stats['strategy_counts']:
                logger.info("  Strategy breakdown for %s:", symbol)
                for strategy_name, counts in stats['strategy_counts'].items():
                    logger.info("    %s: Buy=%d, Sell=%d",
                               strategy_name, counts['buy'], counts['sell'])
            logger.info("---")
