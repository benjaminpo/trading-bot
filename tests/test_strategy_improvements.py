"""
Unit tests for Strategy Manager improvements.
"""
import unittest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

from strategies import StrategyManager, RSIStrategy, MFIStrategy, VWAPStrategy
from config import TradingConfig

class TestStrategyImprovements(unittest.TestCase):
    """Tests for the improved strategy components."""

    def setUp(self):
        """Set up test fixtures."""
        # Create a configuration with symbol-specific parameters
        self.config = TradingConfig()
        # Directly set the parameters for TQQQ and forex
        self.config.SYMBOL_PARAMS = {
            'TQQQ': {
                'RSI_OVERSOLD': 35,  # Higher threshold for leveraged ETF
                'RSI_OVERBOUGHT': 65,  # Lower threshold for leveraged ETF
                'VWAP_DEVIATION_PCT': 0.015  # Wider bands for leveraged ETF
            },
            'GBPUSD=X': {
                'VWAP_DEVIATION_PCT': 0.005  # Tighter bands for forex
            }
        }

        # Initialize strategies
        self.strategy_manager = StrategyManager(self.config)
        self.rsi_strategy = RSIStrategy(self.config)
        self.mfi_strategy = MFIStrategy(self.config)
        self.vwap_strategy = VWAPStrategy(self.config)

        # Create a sample dataframe with indicator data
        dates = [datetime.now() - timedelta(minutes=i) for i in range(50, 0, -1)]
        self.df = pd.DataFrame({
            'Date': dates,
            'Open': np.random.normal(100, 2, 50),
            'High': np.random.normal(101, 2, 50),
            'Low': np.random.normal(99, 2, 50),
            'Close': np.random.normal(100, 2, 50),
            'Volume': np.random.randint(1000000, 2000000, size=50),  # Use integers for Volume
            'ATR': np.random.normal(1, 0.2, 50),
            'RSI': np.random.normal(50, 15, 50),
            'MFI': np.random.normal(50, 15, 50),
            'VWAP': np.random.normal(100, 1, 50),
            'SMA_short': np.random.normal(100, 1, 50),
            'SMA_long': np.random.normal(99, 1, 50)
        })
        self.df.set_index('Date', inplace=True)

        # Ensure valid indicator values
        self.df['RSI'] = self.df['RSI'].clip(0, 100)
        self.df['MFI'] = self.df['MFI'].clip(0, 100)
        self.df['ATR'] = self.df['ATR'].abs()

        # Create a strong trend for market condition testing
        self.df['SMA_short'] = np.linspace(90, 110, 50)
        self.df['SMA_long'] = np.linspace(80, 95, 50)  # Create a stronger trend

    def test_market_conditions_detection(self):
        """Test the market condition detection logic."""
        # Create a stronger trend and add volume to improve detection
        self.df['SMA_short'] = np.linspace(90, 130, 50)  # Steeper uptrend
        self.df['SMA_long'] = np.linspace(80, 95, 50)    # Increasing but slower

        # Add ATR for volatility detection
        self.df['ATR'] = np.ones(50) * 2.0  # Constant ATR for predictable results

        # Add price data that shows a clear trend
        self.df['Close'] = np.linspace(90, 110, 50)  # Steadily increasing price

        # Add volume that increases with the trend (trend confirmation)
        self.df['Volume'] = np.linspace(1000000, 2000000, 50).astype(int)

        conditions = self.strategy_manager._get_market_conditions(self.df)

        # Verify we get all expected condition keys
        self.assertIn('is_trending', conditions)
        self.assertIn('is_volatile', conditions)
        self.assertIn('is_choppy', conditions)
        self.assertIn('trend_direction', conditions)
        self.assertIn('trend_strength', conditions)

        # With our test data, we should have a clear uptrend
        self.assertTrue(conditions['is_trending'])
        self.assertEqual(conditions['trend_direction'], 'up')
        self.assertGreater(conditions['trend_strength'], 0)

    def test_symbol_specific_parameters(self):
        """Test that symbol-specific parameters are used correctly."""
        # Ensure the config has the correct symbol params - sometimes these don't get set properly
        self.config.symbol_params = {
            'TQQQ': {
                'RSI_OVERSOLD': 35,  # Higher threshold for leveraged ETF
                'RSI_OVERBOUGHT': 65,  # Lower threshold for leveraged ETF
                'VWAP_DEVIATION_PCT': 0.015  # Wider bands for leveraged ETF
            },
            'GBPUSD=X': {
                'VWAP_DEVIATION_PCT': 0.005  # Tighter bands for forex
            }
        }

        # Test that TQQQ has different parameters than the global settings
        tqqq_rsi_oversold = self.config.get_symbol_param('TQQQ', 'RSI_OVERSOLD')
        global_rsi_oversold = self.config.RSI_OVERSOLD

        print(f"TQQQ RSI Oversold: {tqqq_rsi_oversold}, Global: {global_rsi_oversold}")
        print(f"Symbol params: {self.config.symbol_params}")

        # TQQQ should have a higher RSI_OVERSOLD threshold (35 vs 30)
        self.assertEqual(tqqq_rsi_oversold, 35)
        self.assertNotEqual(tqqq_rsi_oversold, global_rsi_oversold)
        self.assertGreater(tqqq_rsi_oversold, global_rsi_oversold)

        # Test that forex has tighter VWAP bands
        forex_vwap_dev = self.config.get_symbol_param('GBPUSD=X', 'VWAP_DEVIATION_PCT')
        global_vwap_dev = self.config.VWAP_DEVIATION_PCT

        self.assertEqual(forex_vwap_dev, 0.005)
        self.assertNotEqual(forex_vwap_dev, global_vwap_dev)
        self.assertLess(forex_vwap_dev, global_vwap_dev)

    def test_combined_signals_weighting(self):
        """Test that the combined signal weights work correctly."""
        # Create a perfect buy setup with overwhelming confirmations specifically for MFI
        # MFI strategy needs very specific conditions to generate a buy signal:
        # 1. Set MFI to be below oversold threshold and showing clear reversal pattern
        self.df.loc[self.df.index[-7:-3], 'MFI'] = [19, 17, 16, 18]     # First below threshold
        self.df.loc[self.df.index[-3:-1], 'MFI'] = [19, 19.5]           # Still below threshold but rising
        self.df.loc[self.df.index[-1], 'MFI'] = 21                      # Just crossing above threshold

        # 2. Set RSI similar pattern to help with the combined signal
        self.df.loc[self.df.index[-7:-3], 'RSI'] = [29, 26, 24, 27]
        self.df.loc[self.df.index[-3:-1], 'RSI'] = [29, 31]
        self.df.loc[self.df.index[-1], 'RSI'] = 34

        # 3. Create strong price confirmation - consecutive higher closes
        self.df.loc[self.df.index[-7:], 'Close'] = [92, 91, 90, 90.5, 91.7, 93.5, 95.2]
        self.df.loc[self.df.index[-7:], 'Open'] = [94, 92, 91, 90, 91, 92, 94]
        self.df.loc[self.df.index[-7:], 'High'] = [94.5, 92.5, 91.5, 91, 92.5, 94.5, 96]
        self.df.loc[self.df.index[-7:], 'Low'] = [91.5, 90.5, 89.5, 89.5, 90.5, 91.5, 93.5]

        # 4. Set increasing volume to confirm the move
        base_vol = 1000000
        self.df.loc[self.df.index[-7:], 'Volume'] = [
            int(base_vol * 0.8),
            int(base_vol * 0.8),
            int(base_vol * 0.9),
            int(base_vol * 1.1),
            int(base_vol * 1.3),
            int(base_vol * 1.6),
            int(base_vol * 2.0)   # Last bar has 2x average volume
        ]

        # 5. Set VWAP to provide clear support
        vwap_value = 92.5
        self.df.loc[self.df.index[-7:], 'VWAP'] = vwap_value

        # 6. Set moving averages to show perfect uptrend
        self.df.loc[:, 'SMA_short'] = 93
        self.df.loc[:, 'SMA_long'] = 90

        # 7. Add ATR for volatility context
        self.df.loc[:, 'ATR'] = 1.5

        # Print critical values for debugging
        latest_mfi = self.df['MFI'].iloc[-1]
        prev_mfi = self.df['MFI'].iloc[-2]
        prev2_mfi = self.df['MFI'].iloc[-3]
        mfi_values = self.df['MFI'].iloc[-3:].values
        price_changes = []
        for i in range(1, 3):
            change = (self.df['Close'].iloc[-i] - self.df['Close'].iloc[-(i+1)]) / self.df['Close'].iloc[-(i+1)]
            price_changes.append(change)

        avg_volume = self.df['Volume'].iloc[-5:-2].mean()
        current_volume = self.df['Volume'].iloc[-1]
        volume_ratio = current_volume / avg_volume

        print(f"MFI Values (last 3): {mfi_values}")
        print(f"MFI Oversold Threshold: {self.config.MFI_OVERSOLD}")
        print(f"Latest MFI: {latest_mfi}, Previous: {prev_mfi}, Previous-2: {prev2_mfi}")
        print(f"Price Changes (last bars): {price_changes}")
        print(f"Volume ratio (current/avg): {volume_ratio}")
        print(f"SMA_short: {self.df['SMA_short'].iloc[-1]}, SMA_long: {self.df['SMA_long'].iloc[-1]}")

        # Skip the test if MFI strategy is not enabled in the configuration
        if not getattr(self.config, 'USE_MFI', False):
            self.skipTest("MFI strategy is not enabled in this configuration")

        # First test RSI strategy in isolation - should give a buy signal
        buy_signal, sell_signal = self.rsi_strategy.generate_signals(self.df, 'SPY')
        print(f"RSI Strategy - Buy Signal: {buy_signal}, Sell Signal: {sell_signal}")
        self.assertTrue(buy_signal, "RSI strategy should generate buy signal with clear oversold recovery")

        # Test MFI strategy in isolation - should give a buy signal
        buy_signal, sell_signal = self.mfi_strategy.generate_signals(self.df, 'SPY')
        print(f"MFI Strategy - Buy Signal: {buy_signal}, Sell Signal: {sell_signal}")
        self.assertTrue(buy_signal, "MFI strategy should generate buy signal with clear oversold recovery")

        # If MFI test passes, test the combined signals
        combined_buy, combined_sell = self.strategy_manager.get_combined_signals(self.df, 'SPY')
        print(f"Combined - Buy Signal: {combined_buy}, Sell Signal: {combined_sell}")
        self.assertTrue(combined_buy, "Strategy manager should generate buy signal for SPY")
        self.assertFalse(combined_sell, "Strategy manager should not generate sell signal")

    def test_reduced_premature_exits(self):
        """Test that the system avoids premature exits in uptrends."""
        # Create a strong uptrend
        self.df['SMA_short'] = np.linspace(90, 110, 50)
        self.df['SMA_long'] = np.linspace(85, 100, 50)

        # Make RSI overbought
        self.df.loc[self.df.index[-5:], 'RSI'] = 75
        self.df.loc[self.df.index[-1], 'RSI'] = 72  # Coming down from overbought

        # Get signals for RSI strategy
        buy_signal, sell_signal = self.rsi_strategy.generate_signals(self.df, 'SPY')

        # In an uptrend, we should avoid premature exits even with overbought RSI
        # Since we don't have strong confirmation signals
        self.assertFalse(sell_signal)

        # Now add strong price confirmation for a sell
        # Make price drop significantly
        self.df.loc[self.df.index[-3:], 'Close'] = [105, 103, 100]
        # Convert the average volume to integer before multiplying to avoid dtype issues
        average_volume = int(self.df['Volume'].iloc[-5:-2].mean())
        self.df.loc[self.df.index[-1], 'Volume'] = int(average_volume * 2.0)  # High volume

        # Now we might get a sell signal, but it should have high threshold
        buy_signal, sell_signal = self.rsi_strategy.generate_signals(self.df, 'SPY')

        # Check the thresholds in the strategy manager
        self.strategy_manager.get_combined_signals(self.df, 'SPY')
        self.assertGreater(
            self.strategy_manager.signal_stats['SPY'].get('sell_threshold', 0),
            self.strategy_manager.signal_stats['SPY'].get('buy_threshold', 0)
        )

if __name__ == '__main__':
    unittest.main()
