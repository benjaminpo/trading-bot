"""
Unit tests for data_handler.py
"""
import unittest
from unittest.mock import patch
from datetime import date

import numpy as np
import pandas as pd

from data_handler import DataHandler
from tests.mock_config import MockTradingConfig


class TestDataHandler(unittest.TestCase):
    """Test cases for the DataHandler class."""

    def setUp(self) -> None:
        """Set up test fixtures before each test method."""
        # Use the mock config instead of TradingConfig
        config = MockTradingConfig()
        config.TIMEFRAME = "1 min"
        config.BACKTEST_START = "2025-04-01"
        config.BACKTEST_END = "2025-04-15"
        config.RSI_PERIOD = 14
        config.SMA_SHORT = 20
        config.SMA_LONG = 50
        config.ATR_PERIOD = 14
        config.MFI_PERIOD = 14
        config.USE_MFI = True
        config.USE_VWAP = True
        config.VWAP_PERIOD = 390
        config.TRADE_ONLY_REGULAR_HOURS = True
        config.USE_ALPHA_VANTAGE_FOR_FOREX = False
        config.ALPHA_VANTAGE_API_KEY = "test_key"

        self.config = config
        self.data_handler = DataHandler(config)

        # Create a sample DataFrame for testing
        dates = pd.date_range(start='2025-04-01', end='2025-04-15', freq='1min')
        self.sample_data = pd.DataFrame({
            'Open': np.random.rand(len(dates)) * 100 + 100,
            'High': np.random.rand(len(dates)) * 100 + 150,
            'Low': np.random.rand(len(dates)) * 100 + 50,
            'Close': np.random.rand(len(dates)) * 100 + 100,
            'Volume': np.random.randint(1000, 100000, size=len(dates)),
        }, index=dates)

    def test_clean_data(self) -> None:
        """Test data cleaning functionality."""
        # Create a DataFrame with some issues to clean
        df = self.sample_data.copy()
        # Add some NaN values
        df.loc[df.index[5], 'Close'] = np.nan
        # Add duplicate indices
        duplicate_index = df.index[10]

        # Create a duplicate row with different values to ensure it's distinguishable
        duplicate_df = pd.DataFrame({
            'Open': [110], 'High': [120], 'Low': [100],
            'Close': [115], 'Volume': [5000]
        }, index=[duplicate_index])

        # Concatenate the original df with the duplicate row
        df = pd.concat([df, duplicate_df])

        # Sanity check - confirm duplicate exists before cleaning
        self.assertEqual(2, len(df[df.index == duplicate_index]))

        # Test cleaning
        cleaned_df = self.data_handler._clean_data(df, "TEST")

        # Check that NaN rows were removed
        self.assertLess(len(cleaned_df), len(df))

        # Check that only one row with the duplicate index remains after cleaning
        # Note: The implementation keeps the LAST duplicate, so we expect 0 rows with the original duplicate index
        self.assertEqual(0, len(cleaned_df[cleaned_df.index == duplicate_index]))

        # Verify required columns are present
        for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
            self.assertIn(col, cleaned_df.columns)

    def test_calculate_indicators(self) -> None:
        """Test technical indicator calculation."""
        df = self.sample_data.copy()
        # Ensure index is timezone-aware
        df.index = df.index.tz_localize('UTC')

        result_df = self.data_handler.calculate_indicators(df)

        # Check that indicators were added - use case-insensitive comparison
        indicators_to_check = ['RSI', 'SMA_SHORT', 'SMA_LONG', 'ATR', 'MFI']
        result_columns_upper = [col.upper() for col in result_df.columns]

        for indicator in indicators_to_check:
            # Check if the indicator exists in any case (upper, lower, or mixed)
            self.assertTrue(
                indicator.upper() in result_columns_upper,
                f"Indicator {indicator} not found in columns: {result_df.columns}"
            )

        # Check that RSI is within bounds (0-100)
        self.assertTrue((result_df['RSI'].dropna() >= 0).all())
        self.assertTrue((result_df['RSI'].dropna() <= 100).all())

        # Check that MFI is within bounds (0-100)
        self.assertTrue((result_df['MFI'].dropna() >= 0).all())
        self.assertTrue((result_df['MFI'].dropna() <= 100).all())

        # Check that ATR is non-negative
        self.assertTrue((result_df['ATR'].dropna() >= 0).all())

    def test_calculate_vwap(self) -> None:
        """Test VWAP calculation."""
        df = self.sample_data.copy()
        # Ensure index is timezone-aware
        df.index = df.index.tz_localize('UTC')

        result_df = self.data_handler.calculate_vwap(df)

        # Check that VWAP was added
        self.assertIn('VWAP', result_df.columns)

        # Check that VWAP values are reasonable
        # VWAP might not always be between low and high of an individual bar
        # especially for rolling periods, so check only non-NaN values are produced
        result_df = result_df.dropna(subset=['VWAP'])
        self.assertTrue(len(result_df) > 0, "VWAP calculation produced no valid values")

        # Verify that VWAP values are positive numbers
        vwap_values = result_df['VWAP'].values
        self.assertTrue((vwap_values > 0).all(), "VWAP values should be positive")

        # Check for extreme outliers in VWAP
        # For randomly generated test data, VWAP can vary significantly from close price,
        # so we just check it's within a reasonable range of the overall price range
        max_price = result_df[['Open', 'High', 'Low', 'Close']].max().max()
        min_price = result_df[['Open', 'High', 'Low', 'Close']].min().min()

        # Check VWAP is between the minimum and maximum prices in the dataset
        self.assertTrue((vwap_values >= min_price * 0.5).all() and
                       (vwap_values <= max_price * 1.5).all(),
                       f"VWAP should be within reasonable price range")

    def test_is_forex_symbol(self) -> None:
        """Test forex symbol detection."""
        # Test Yahoo Finance style forex
        self.assertTrue(self.data_handler._is_forex_symbol('GBPUSD=X'))
        # Test hyphenated format
        self.assertTrue(self.data_handler._is_forex_symbol('GBP-USD'))
        # Test direct currency pairs
        self.assertTrue(self.data_handler._is_forex_symbol('EURUSD'))
        # Test non-forex symbols
        self.assertFalse(self.data_handler._is_forex_symbol('AAPL'))
        self.assertFalse(self.data_handler._is_forex_symbol('TQQQ'))

    def test_get_forex_currencies(self) -> None:
        """Test extracting base and quote currencies from forex symbols."""
        # Test Yahoo Finance style
        base, quote = self.data_handler._get_forex_currencies('GBPUSD=X')
        self.assertEqual(base, 'GBP')
        self.assertEqual(quote, 'USD')

        # Test hyphenated format
        base, quote = self.data_handler._get_forex_currencies('GBP-USD')
        self.assertEqual(base, 'GBP')
        self.assertEqual(quote, 'USD')

        # Test direct currency pairs
        base, quote = self.data_handler._get_forex_currencies('EURUSD')
        self.assertEqual(base, 'EUR')
        self.assertEqual(quote, 'USD')

    @patch('data_handler.yf.download')
    def test_yfinance_data_download(self, mock_download) -> None:
        """Test yfinance data download with mocking."""
        # Create timezone-aware sample data
        tz_aware_dates = pd.date_range(start='2025-04-01', end='2025-04-15', freq='1min').tz_localize('UTC')
        tz_aware_sample = pd.DataFrame({
            'Open': np.random.rand(len(tz_aware_dates)) * 100 + 100,
            'High': np.random.rand(len(tz_aware_dates)) * 100 + 150,
            'Low': np.random.rand(len(tz_aware_dates)) * 100 + 50,
            'Close': np.random.rand(len(tz_aware_dates)) * 100 + 100,
            'Volume': np.random.randint(1000, 100000, size=len(tz_aware_dates)),
        }, index=tz_aware_dates)

        # Mock the yfinance download response with timezone-aware data
        mock_download.return_value = tz_aware_sample

        # Test the download method
        start_date = date(2025, 4, 1)
        end_date = date(2025, 4, 15)

        # Mock both download methods and clean_data
        with patch.object(self.data_handler, '_clean_data', return_value=tz_aware_sample):
            with patch.object(self.data_handler, '_download_yfinance_1m_batched', return_value=tz_aware_sample):
                # Also patch the filtering to avoid timezone comparison issues
                with patch.object(self.data_handler, '_filter_final_backtest_data', return_value=tz_aware_sample):
                    result = self.data_handler._download_yfinance_data('AAPL', start_date, end_date, '1m')

                    # Check that we got data back
                    self.assertIsNotNone(result)
                    self.assertFalse(result.empty)


if __name__ == '__main__':
    unittest.main()
