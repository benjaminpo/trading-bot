"""
Data Handler Module

This module manages data retrieval and processing from various sources.
"""

import logging
import os
import time
from datetime import datetime, timedelta, date, time as dt_time
from typing import Optional, Dict, Tuple
import glob
import asyncio

import pandas as pd
import yfinance as yf
from ib_insync import IB, Stock, Forex, util
import pytz

from config import TradingConfig

logger = logging.getLogger(__name__)

# Timeframe mapping
IB_YF_TIMEFRAME_MAP = {
    "1 min": "1m",
    "5 mins": "5m",
    "15 mins": "15m",
    "30 mins": "30m",
    "1 hour": "1h",
    "1 day": "1d",
}
YF_IB_TIMEFRAME_MAP = {v: k for k, v in IB_YF_TIMEFRAME_MAP.items()}  # Reverse map

# Alpha Vantage timeframe mapping
ALPHA_VANTAGE_TIMEFRAME_MAP = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "60m": "60min",
    "1h": "60min",
    "1d": "daily"
}

class DataError(Exception):
    """Data retrieval or processing error."""


class DataHandler:
    """Handles data retrieval and preprocessing for trading."""

    def __init__(self, config: TradingConfig):
        """Initialize the data handler.

        Args:
            config: Configuration settings
        """
        self.config = config
        self.data_cache: Dict[str, pd.DataFrame] = {}
        self.min_bars_needed = self._calculate_min_bars()

        # Check if we're in test mode
        self.test_mode = os.environ.get('DATA_HANDLER_TEST_MODE', 'False').lower() == 'true'
        if self.test_mode:
            logger.debug("DataHandler initialized in TEST MODE - caching disabled")

    def _calculate_min_bars(self) -> int:
        """Calculate the minimum number of bars required for indicators."""
        periods = [
            self.config.RSI_PERIOD + 1,
            self.config.SMA_LONG,
            self.config.ATR_PERIOD + 1,
        ]
        if self.config.USE_MFI:
            periods.append(self.config.MFI_PERIOD + 1)

        # Determine VWAP numeric period for calculation needs
        vwap_numeric_period = 20  # Default if not specified or invalid
        if isinstance(self.config.vwap_period, str):
            if self.config.vwap_period == 'D':
                vwap_numeric_period = 390
            elif self.config.vwap_period == 'W':
                vwap_numeric_period = 1950
            else:
                try:
                    vwap_numeric_period = int(self.config.vwap_period)
                except ValueError:
                    logger.warning(
                        "Unknown VWAP period string '%s' in min_bars calc, using default %d",
                        self.config.vwap_period, vwap_numeric_period
                    )
        elif isinstance(self.config.vwap_period, int):
            vwap_numeric_period = self.config.vwap_period
        else:
            logger.warning(
                "Invalid VWAP_PERIOD type: %s in min_bars calc, using default %d",
                type(self.config.vwap_period), vwap_numeric_period
            )

        if self.config.USE_VWAP:
            periods.append(vwap_numeric_period)

        calculated_min = max(periods) if periods else 20
        logger.debug("Calculated min_bars_needed: %d based on periods: %s", calculated_min, periods)
        return calculated_min

    def _get_yfinance_timeframe(self) -> str:
        """Get the yfinance-compatible timeframe string."""
        return IB_YF_TIMEFRAME_MAP.get(self.config.TIMEFRAME, self.config.TIMEFRAME)

    def _get_cache_filepath(self, symbol: str, start_date: date, end_date: date) -> str:
        """Generate the filepath for cached data."""
        data_dir = 'data'
        os.makedirs(data_dir, exist_ok=True)
        yf_timeframe = self._get_yfinance_timeframe()
        filename = f"{symbol}_{start_date.strftime('%Y-%m-%d')}_" \
                   f"{end_date.strftime('%Y-%m-%d')}_{yf_timeframe}.csv"
        return os.path.join(data_dir, filename)

    def _clean_data(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Clean and validate the DataFrame. (Simplified for brevity, retains core logic)"""
        if df.empty:
            logger.warning("DataFrame for %s is empty before cleaning.", symbol)
            return df

        # --- Column Handling ---
        df = self._flatten_and_standardize_columns(df, symbol)
        if df.empty:
            return df  # Return early if flattening failed

        # --- Index Handling ---
        df = self._ensure_datetime_index(df, symbol)
        if df.empty:
            return df  # Return early if index handling failed

        # --- Column Validation ---
        df = self._validate_and_adjust_ohlcv(df, symbol)
        if df.empty:
            return df  # Return early if validation failed

        # --- Data Type Conversion and NaN Handling ---
        df = self._handle_nan_and_types(df, symbol)
        if df.empty:
            return df  # Return early if NaN handling failed

        # --- Timezone Handling ---
        df = self._handle_timezone(df, symbol)
        if df.empty:
            return df  # Return early if timezone handling failed

        # --- Final Steps ---
        df = self._remove_duplicates_and_sort(df, symbol)

        df = df.sort_index()
        return df

    def _flatten_and_standardize_columns(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Helper to flatten MultiIndex and standardize column names."""
        if isinstance(df.columns, pd.MultiIndex):
            logger.debug(
                "Flattening MultiIndex columns for %s. Levels: %s",
                symbol, df.columns.levels
            )
            # Attempt to select the level containing OHLCV names (usually level 0 or -1)
            try:
                # Try first level first, often contains 'Open', 'High', etc.
                df.columns = df.columns.get_level_values(0)
                # Check if we got reasonable names, otherwise try last level
                if not any(col in ['Open', 'High', 'Low', 'Close', 'Volume', 'Adj Close']
                           for col in df.columns):
                    logger.debug("Level 0 didn't yield OHLCV names, trying level -1.")
                    df.columns = df.columns.get_level_values(-1)
            except (ValueError, KeyError, TypeError) as e:
                logger.error(
                    "Failed to flatten MultiIndex for %s: %s. Cannot proceed.",
                    symbol, e
                )
                return pd.DataFrame()  # Return empty if flattening fails
            except Exception as e:
                # Catch other specific exceptions as needed
                logger.error(
                    "Unexpected error flattening MultiIndex for %s: %s",
                    symbol, e
                )
                raise

            if df.columns.duplicated().any():
                logger.warning(
                    "Duplicate columns after flattening for %s: %s. Keeping first.",
                    symbol, df.columns[df.columns.duplicated(keep=False)]
                )  # Log all duplicates
                df = df.loc[:, ~df.columns.duplicated(keep='first')]

        # Standardize column names (lowercase and rename)
        try:
            df.columns = df.columns.str.lower()
        except AttributeError:  # Handle non-string columns
            df.columns = [str(col).lower() for col in df.columns]
        except Exception as e:
            # Catch other specific exceptions as needed
            logger.error(
                "Unexpected error lowering column names for %s: %s",
                symbol, e
            )
            raise

        rename_map = {
            'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close',
            'adj close': 'Adj Close', 'volume': 'Volume', 'datetime': 'Datetime',
            'date': 'Date'
        }
        # Use .rename() which is safer than inplace=True
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
        return df

    def _ensure_datetime_index(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Helper to ensure the DataFrame has a DatetimeIndex."""
        if 'Datetime' in df.columns and not isinstance(df.index, pd.DatetimeIndex):
            logger.debug("Setting 'Datetime' column as index for %s", symbol)
            try:
                df = df.set_index('Datetime')
            except KeyError:
                logger.error("'Datetime' column missing before set_index for %s.", symbol)
                return pd.DataFrame()
            except (ValueError, TypeError) as e:
                logger.error(
                    "Error setting 'Datetime' as index for %s: %s",
                    symbol, e
                )
                return pd.DataFrame()
        elif 'Date' in df.columns and not isinstance(df.index, pd.DatetimeIndex):
            logger.debug("Setting 'Date' column as index for %s", symbol)
            try:
                df = df.set_index('Date')
            except KeyError:
                logger.error("'Date' column missing before set_index for %s.", symbol)
                return pd.DataFrame()
            except (ValueError, TypeError) as e:
                logger.error(
                    "Error setting 'Date' as index for %s: %s",
                    symbol, e
                )
                return pd.DataFrame()

        if not isinstance(df.index, pd.DatetimeIndex):
            try:
                logger.debug("Converting index to DatetimeIndex for %s", symbol)
                df.index = pd.to_datetime(df.index, errors='coerce')
                original_len = len(df)
                df = df.dropna(subset=[df.index.name])  # Drop NaT indices
                if len(df) < original_len:
                    logger.warning(
                        "Dropping %d rows with invalid index dates for %s.",
                        original_len - len(df), symbol
                    )
                if df.empty:
                    logger.error(
                        "DataFrame for %s empty after index conversion/dropping NaT.",
                        symbol
                    )
                    return pd.DataFrame()
            except (ValueError, TypeError) as e:
                logger.error(
                    "Error converting index to datetime for %s: %s. Returning empty.",
                    symbol, e
                )
                return pd.DataFrame()

        if df.index.name is None or df.index.name.lower() in ['date', 'datetime']:
            df.index.name = 'Datetime'
        return df

    def _validate_and_adjust_ohlcv(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Helper to validate required OHLCV columns and use Adj Close if needed."""
        if 'Close' not in df.columns and 'Adj Close' in df.columns:
            logger.info("Using 'Adj Close' as 'Close' for %s.", symbol)
            df = df.rename(columns={'Adj Close': 'Close'})

        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            logger.error(
                "Missing required columns %s for %s. Found: %s",
                missing_cols, symbol, df.columns.tolist()
            )
            return pd.DataFrame()
        return df

    def _handle_nan_and_types(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Helper to convert OHLCV to numeric and drop NaNs."""
        required_cols = ['Open', 'High', 'Low', 'Close', 'Volume']
        for col in required_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')

        original_len = len(df)
        df = df.dropna(subset=required_cols)
        if len(df) < original_len:
            logger.warning(
                "Dropping %d rows with NaN values in OHLCV for %s.",
                original_len - len(df), symbol
            )
        if df.empty:
            logger.error("DataFrame for %s empty after dropping NaN OHLCV.", symbol)
            return pd.DataFrame()
        return df

    def _handle_timezone(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Helper to ensure index is timezone-aware (UTC)."""
        try:
            if df.index.tz is None:
                logger.debug(
                    "Localizing naive index to America/New_York then converting to UTC for %s",
                    symbol
                )
                df.index = df.index.tz_localize(
                    'America/New_York',
                    ambiguous='infer',
                    nonexistent='shift_forward'
                ).tz_convert('UTC')
            elif df.index.tz != pytz.UTC:
                logger.debug("Converting index from %s to UTC for %s", df.index.tz, symbol)
                df.index = df.index.tz_convert('UTC')
        except (pytz.NonExistentTimeError, pytz.AmbiguousTimeError) as tz_err:
            logger.warning(
                "Could not localize/convert index timezone for %s using NY: %s. Attempting UTC.",
                symbol, tz_err
            )
            if df.index.tz is None:
                try:
                    df.index = df.index.tz_localize('UTC')
                    logger.debug("Localized naive index directly to UTC for %s", symbol)
                except (ValueError, TypeError) as final_tz_err:
                    logger.error(
                        "Failed to localize index to UTC for %s: %s. Returning empty.",
                        symbol, final_tz_err
                    )
                    return pd.DataFrame()
        except (ValueError, TypeError) as e:
            logger.error(
                "Unexpected error handling timezone for %s: %s. Returning empty.",
                symbol, e
            )
            return pd.DataFrame()
        return df

    def _remove_duplicates_and_sort(self, df: pd.DataFrame, symbol: str) -> pd.DataFrame:
        """Helper to remove duplicate indices and sort."""
        duplicates_before = df.index.duplicated().sum()
        if duplicates_before > 0:
            # Keep 'last' duplicates instead of removing all duplicates
            df = df[~df.index.duplicated(keep='last')]
            logger.debug(
                "Removed %d duplicate index entries for %s, keeping last.",
                duplicates_before, symbol
            )
        return df

    def _is_forex_symbol(self, symbol: str) -> bool:
        """Determine if a symbol is a forex pair."""
        # Common patterns for forex symbols in Yahoo Finance
        return (
            '=' in symbol  # Yahoo style forex (e.g., GBPUSD=X)
            or '-' in symbol and len(symbol.split('-')) == 2  # Hyphenated format
            or (len(symbol) == 6 and not symbol.isdigit())  # Direct currency pairs like 'EURUSD'
        )

    def _get_forex_currencies(self, symbol: str) -> Tuple[str, str]:
        """Extract base and quote currency from a forex symbol."""
        if '=' in symbol:
            # Yahoo style: GBPUSD=X
            pairs = symbol.split('=')[0]
            if len(pairs) >= 6:
                return pairs[:3], pairs[3:6]
            return pairs[:3], pairs[3:]
        elif '-' in symbol:
            # Hyphenated: GBP-USD
            parts = symbol.split('-')
            return parts[0], parts[1]
        else:
            # Direct pairs like EURUSD
            if len(symbol) >= 6:
                return symbol[:3], symbol[3:6]
            return symbol[:3], symbol[3:]

    def update_cache(self, symbol: str, df: pd.DataFrame) -> None:
        """Update the in-memory cache with data for a symbol.

        Args:
            symbol: The trading symbol
            df: DataFrame with OHLCV and indicator data
        """
        if self.test_mode:
            logger.debug("Cache update skipped in test mode")
            return

        if df is None or df.empty:
            logger.warning("Cannot update cache with empty DataFrame for %s", symbol)
            return

        self.data_cache[symbol] = df.copy()
        logger.debug("Updated in-memory cache for %s with %d rows", symbol, len(df))

    def _save_to_cache(self, df: pd.DataFrame, symbol: str, start_date: date, end_date: date, filepath: str) -> bool:
        """Save dataframe to a CSV file for future use.

        Args:
            df: DataFrame to save
            symbol: Symbol the data is for
            start_date: Start date of the data
            end_date: End date of the data
            filepath: Path where to save the file

        Returns:
            True if successful, False otherwise
        """
        if self.test_mode:
            logger.debug("Cache file save skipped in test mode")
            return False

        if df is None or df.empty:
            logger.warning("Cannot save empty DataFrame to cache for %s", symbol)
            return False

        try:
            data_dir = os.path.dirname(filepath)
            os.makedirs(data_dir, exist_ok=True)

            df.to_csv(filepath)
            logger.info("Saved %d rows of data for %s from %s to %s to cache file: %s",
                      len(df), symbol,
                      start_date.strftime('%Y-%m-%d'),
                      end_date.strftime('%Y-%m-%d'),
                      filepath)
            return True

        except Exception as e:
            logger.error("Error saving cache file for %s: %s", symbol, e)
            return False

    def get_cached_data(self, symbol: str) -> Optional[pd.DataFrame]:
        """Get cached data for a symbol from in-memory cache.

        Args:
            symbol: The trading symbol

        Returns:
            DataFrame with cached data or None if not in cache
        """
        if self.test_mode:
            logger.debug("Cache retrieval skipped in test mode")
            return None

        if symbol in self.data_cache and not self.data_cache[symbol].empty:
            logger.debug("Retrieved %d rows for %s from in-memory cache",
                       len(self.data_cache[symbol]), symbol)
            return self.data_cache[symbol].copy()

        logger.debug("No cached data found for %s", symbol)
        return None

    def _filter_final_backtest_data(self, df: pd.DataFrame, start_date: date, end_date: date) -> pd.DataFrame:
        """Filter the dataframe to the requested date range.

        Args:
            df: DataFrame to filter
            start_date: Start date for filtering
            end_date: End date for filtering

        Returns:
            Filtered DataFrame
        """
        if df.empty:
            return df

        # Convert to datetime64 for filtering
        start_dt = pd.Timestamp(start_date).tz_localize('UTC')
        # End of day for the end date
        end_dt = pd.Timestamp(end_date).replace(hour=23, minute=59, second=59).tz_localize('UTC')

        # Make sure index is datetime
        if not isinstance(df.index, pd.DatetimeIndex):
            logger.warning("DataFrame index not datetime for filtering. Attempting conversion.")
            try:
                df.index = pd.to_datetime(df.index)
            except:
                logger.error("Failed to convert index to datetime for filtering.")
                return pd.DataFrame()

        # Make sure index is timezone aware
        if df.index.tz is None:
            logger.debug("Localizing index to UTC for filtering")
            df.index = df.index.tz_localize('UTC', ambiguous='infer')
        elif df.index.tz != pytz.UTC:
            logger.debug("Converting index timezone from %s to UTC for filtering", df.index.tz)
            df.index = df.index.tz_convert('UTC')

        # Apply date range filter
        filtered_df = df[(df.index >= start_dt) & (df.index <= end_dt)]

        logger.debug("Filtered dataframe from %d to %d rows", len(df), len(filtered_df))
        return filtered_df

    async def _fetch_ib_historical_data(self, symbol: str, start_date: date, end_date: date, ib: IB) -> Optional[pd.DataFrame]:
        """Fetch historical data from IB specifically for backtesting.

        This method attempts to retrieve more historical data than the live data method,
        by making multiple requests with longer durations to get complete backtesting data.

        Args:
            symbol: The trading symbol to fetch data for
            start_date: Start date for the backtest period
            end_date: End date for the backtest period
            ib: Connected IB instance

        Returns:
            DataFrame with OHLCV data for the backtest period, or None if data couldn't be loaded
        """
        logger.info("Fetching historical backtest data from IB for %s from %s to %s",
                   symbol, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'))

        # Determine if this is a forex pair
        is_forex = self._is_forex_symbol(symbol)

        # Create the appropriate contract
        if is_forex:
            # Extract currencies for forex symbols
            from_currency, to_currency = self._get_forex_currencies(symbol)
            contract = Forex(from_currency + to_currency)
            logger.info("Created Forex contract for %s: %s", symbol, from_currency + to_currency)
        else:
            # For stocks and ETFs use the standard Stock contract
            contract = Stock(symbol, 'SMART', 'USD')
            logger.info("Created Stock contract for %s", symbol)

        try:
            logger.debug("Qualifying contract for %s...", symbol)
            await ib.qualifyContractsAsync(contract)
            logger.debug("Contract qualified for %s", symbol)
        except Exception as e:
            logger.error("Error qualifying contract for %s: %s", symbol, e)
            if is_forex:
                logger.warning("Failed to qualify forex contract for %s. Will try with the direct format...", symbol)
                try:
                    # Try with direct format
                    direct_pair = symbol.replace('-', '').replace('=X', '')
                    if len(direct_pair) == 6:  # Valid currency pair length
                        contract = Forex(direct_pair[:3] + direct_pair[3:])
                        await ib.qualifyContractsAsync(contract)
                        logger.info("Successfully qualified alternative forex format for %s: %s", symbol, direct_pair)
                    else:
                        return None
                except Exception as e2:
                    logger.error("All attempts to qualify forex contract failed for %s: %s", symbol, e2)
                    return None
            else:
                return None

        # Configure request parameters
        bar_size = self.config.TIMEFRAME  # e.g., "1 min", "5 mins"
        what_to_show = 'MIDPOINT' if is_forex else 'TRADES'

        # For backtesting, we need to retrieve data in chunks due to IB limitations
        # IB has limits on how much data can be retrieved in a single request

        # Calculate date chunks based on bar size
        chunks = []

        if bar_size == "1 min":
            # For 1-minute data, IB typically limits to 1-2 weeks at a time
            chunk_size = timedelta(days=7)
        elif bar_size == "5 mins":
            # For 5-minute data, can request about a month
            chunk_size = timedelta(days=30)
        elif "hour" in bar_size:
            # For hourly data, can request several months
            chunk_size = timedelta(days=60)
        else:
            # For daily or other data, can request a year or more
            chunk_size = timedelta(days=365)

        # Create date chunks for making multiple requests
        current_date = start_date
        while current_date <= end_date:
            chunk_end = min(current_date + chunk_size, end_date)
            chunks.append((current_date, chunk_end))
            current_date = chunk_end + timedelta(days=1)  # Move to next day after chunk

        logger.info("Created %d date chunks for retrieving %s data from IB", len(chunks), symbol)

        # Get data for each chunk
        all_data = []

        for i, (chunk_start, chunk_end) in enumerate(chunks):
            logger.info("Requesting chunk %d/%d: %s to %s",
                      i+1, len(chunks),
                      chunk_start.strftime('%Y-%m-%d'),
                      chunk_end.strftime('%Y-%m-%d'))

            # Calculate duration string based on the chunk size
            days_diff = (chunk_end - chunk_start).days + 1

            if days_diff <= 1:
                duration_str = "1 D"
            elif days_diff <= 7:
                duration_str = "1 W"
            elif days_diff <= 14:
                duration_str = "2 W"
            elif days_diff <= 30:
                duration_str = "1 M"
            elif days_diff <= 60:
                duration_str = "2 M"
            elif days_diff <= 90:
                duration_str = "3 M"
            elif days_diff <= 180:
                duration_str = "6 M"
            else:
                duration_str = "1 Y"

            # Convert end date to datetime for IB request
            end_datetime = datetime.combine(chunk_end, dt_time.max)
            end_datetime_str = end_datetime.strftime('%Y%m%d %H:%M:%S')

            # Use regular trading hours based on config
            use_rth = not is_forex and self.config.TRADE_ONLY_REGULAR_HOURS

            logger.info(
                "Requesting IB data chunk for %s: EndDate='%s', Duration='%s', BarSize='%s', RTH=%s",
                symbol, end_datetime_str, duration_str, bar_size, use_rth
            )

            try:
                # Request the historical data
                bars = await ib.reqHistoricalDataAsync(
                    contract,
                    endDateTime=end_datetime_str,
                    durationStr=duration_str,
                    barSizeSetting=bar_size,
                    whatToShow=what_to_show,
                    useRTH=use_rth,
                    formatDate=2  # Return as UTC datetime
                )

                logger.info("Received %d bars for chunk %d", len(bars) if bars else 0, i+1)

                if not bars:
                    logger.warning("No bars received for chunk %d", i+1)
                    continue

                # Process bars for this chunk
                chunk_df = util.df(bars)
                if chunk_df is None or chunk_df.empty:
                    logger.warning("Empty DataFrame after conversion for chunk %d", i+1)
                    continue

                # IB returns UTC if formatDate=2
                chunk_df = chunk_df.rename(columns={
                    'date': 'Datetime',
                    'open': 'Open',
                    'high': 'High',
                    'low': 'Low',
                    'close': 'Close',
                    'volume': 'Volume'
                })
                chunk_df = chunk_df.set_index('Datetime')
                chunk_df.index = pd.to_datetime(chunk_df.index)

                # Clean the chunk data
                chunk_clean = self._clean_data(chunk_df, f"{symbol} [IB chunk {i+1}]")

                if chunk_clean is not None and not chunk_clean.empty:
                    all_data.append(chunk_clean)
                    logger.info("Added %d cleaned rows from chunk %d", len(chunk_clean), i+1)
                else:
                    logger.warning("Chunk %d data became empty after cleaning", i+1)

            except Exception as e:
                logger.error("Error retrieving chunk %d: %s", i+1, e)

            # Wait between requests to avoid overwhelming IB API
            await asyncio.sleep(1)

        # Combine all chunks
        if not all_data:
            logger.warning("No data was retrieved from any chunks for %s", symbol)
            return None

        try:
            # Concatenate all chunks
            df_combined = pd.concat(all_data)

            # Remove duplicates that might occur at chunk boundaries
            duplicates_before = df_combined.index.duplicated().sum()
            if duplicates_before > 0:
                df_combined = df_combined[~df_combined.index.duplicated(keep='last')]
                logger.info("Removed %d duplicate rows at chunk boundaries", duplicates_before)

            # Sort by index to ensure chronological order
            df_combined = df_combined.sort_index()

            # Filter to the requested date range
            start_dt = pd.Timestamp(start_date).tz_localize('UTC')
            end_dt = pd.Timestamp(end_date).replace(hour=23, minute=59, second=59).tz_localize('UTC')

            df_filtered = df_combined[(df_combined.index >= start_dt) & (df_combined.index <= end_dt)]

            logger.info("Successfully retrieved %d rows of IB data for %s after combining chunks and filtering",
                       len(df_filtered), symbol)

            return df_filtered

        except Exception as e:
            logger.error("Error combining chunk data for %s: %s", symbol, e)
            return None

    def load_backtest_data(self, symbol: str, start_date: date, end_date: date, ib_connection: Optional[IB] = None) -> Optional[pd.DataFrame]:
        """Load historical data for backtesting.

        Args:
            symbol: The trading symbol to load data for
            start_date: Start date for the backtest period
            end_date: End date for the backtest period
            ib_connection: Optional connection to Interactive Brokers to attempt data retrieval

        Returns:
            DataFrame with OHLCV data for the backtest period, or None if data couldn't be loaded
        """
        logger.info("Loading backtest data for %s from %s to %s",
                    symbol, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'))

        # Try IB data first if connection is provided
        if ib_connection and ib_connection.isConnected():
            logger.info("Attempting to fetch %s backtest data from Interactive Brokers...", symbol)
            try:
                df_ib = asyncio.run(self._fetch_ib_historical_data(symbol, start_date, end_date, ib_connection))

                if df_ib is not None and not df_ib.empty:
                    logger.info("Successfully retrieved %d data points from IB for %s", len(df_ib), symbol)
                    # Calculate indicators
                    df_with_indicators = self.calculate_indicators(df_ib)

                    if df_with_indicators is not None and not df_with_indicators.empty:
                        # Cache the data for future use
                        self.update_cache(symbol, df_with_indicators)

                        # Save to file for future use
                        cache_filepath = self._get_cache_filepath(symbol, start_date, end_date)
                        self._save_to_cache(df_with_indicators, symbol, start_date, end_date, filepath=cache_filepath)

                        return df_with_indicators
                    else:
                        logger.warning("Failed to calculate indicators for IB data for %s", symbol)
                else:
                    logger.warning("Failed to retrieve complete data from IB for %s. Falling back to alternative sources.", symbol)
            except Exception as e:
                logger.warning("Error fetching data from IB for %s: %s. Falling back to alternative sources.", symbol, e)

        # First check in-memory cache
        cached_data = self.get_cached_data(symbol)
        if cached_data is not None:
            logger.info("Using cached data for %s", symbol)
            # Filter to the requested date range
            filtered_data = self._filter_final_backtest_data(cached_data, start_date, end_date)
            if not filtered_data.empty:
                return filtered_data
            logger.warning("Cached data for %s doesn't cover the requested date range", symbol)

        # Check for data files in the data directory
        data_dir = 'data'
        yf_timeframe = self._get_yfinance_timeframe()
        pattern = os.path.join(data_dir, f"{symbol}_*_{yf_timeframe}.csv")
        found_files = glob.glob(pattern)

        if found_files:
            logger.info("Found %d data files for %s. Trying to use the most recent ones.", len(found_files), symbol)

            # Sort files by date to prioritize the most recent ones
            sorted_files = sorted(found_files, reverse=True)

            # Try each file to see if it covers our date range
            for file_path in sorted_files:
                try:
                    logger.info("Loading data from %s", file_path)
                    file_df = pd.read_csv(file_path, parse_dates=True, index_col=0)

                    if file_df is not None and not file_df.empty:
                        file_df = self._clean_data(file_df, f"{symbol}-backtest")

                        if file_df is not None and not file_df.empty:
                            # Filter to the requested date range
                            filtered_df = self._filter_final_backtest_data(file_df, start_date, end_date)

                            if not filtered_df.empty:
                                logger.info("Successfully loaded %d rows from %s for backtest",
                                           len(filtered_df), file_path)
                                # Add indicators before returning
                                result_df = self.calculate_indicators(filtered_df)
                                # Cache for future use
                                self.update_cache(symbol, result_df)
                                return result_df

                            logger.info("File %s doesn't cover the requested date range", file_path)
                except Exception as e:
                    logger.warning("Error loading file %s: %s", file_path, e)
                    continue

        # If no suitable cached files were found, download from yfinance
        logger.info("No suitable cached data found. Downloading from yfinance for %s", symbol)

        try:
            # Provide some buffer days before and after to ensure we have enough data for indicators
            buffer_days = 10  # Add buffer days for indicator calculation
            download_start = start_date - timedelta(days=buffer_days)
            download_end = end_date + timedelta(days=1)  # +1 to make end date inclusive

            # Download data
            df = self._download_yfinance_data(symbol, download_start, download_end, self.config.TIMEFRAME)

            if df is not None and not df.empty:
                # Calculate indicators
                df_with_indicators = self.calculate_indicators(df)

                # Filter to the exact requested date range
                result_df = self._filter_final_backtest_data(df_with_indicators, start_date, end_date)

                if not result_df.empty:
                    logger.info("Successfully downloaded and prepared %d rows for %s backtest",
                               len(result_df), symbol)

                    # Cache the data for future use
                    self.update_cache(symbol, result_df)

                    # Save to file for future use
                    cache_filepath = self._get_cache_filepath(symbol, start_date, end_date)
                    self._save_to_cache(result_df, symbol, start_date, end_date, filepath=cache_filepath)

                    return result_df

                logger.warning("Downloaded data for %s doesn't cover the requested date range", symbol)
                return None

            logger.warning("Failed to download data for %s from yfinance", symbol)
            return None

        except Exception as e:
            logger.error("Error preparing backtest data for %s: %s", symbol, e, exc_info=True)
            return None

    def _download_yfinance_data(self, symbol: str, start_date: date, end_date: date, timeframe: str) -> Optional[pd.DataFrame]:
        """Download historical data from Yahoo Finance.

        Args:
            symbol: Trading symbol
            start_date: Start date for data
            end_date: End date for data
            timeframe: Timeframe string (e.g., "1m", "5m", "1d")

        Returns:
            DataFrame with OHLCV data or None if failed
        """
        logger.info("Downloading data from Yahoo Finance for %s from %s to %s (timeframe: %s)",
                  symbol, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'), timeframe)

        try:
            # Convert IB timeframe to yfinance format if needed
            yf_timeframe = IB_YF_TIMEFRAME_MAP.get(timeframe, timeframe)

            # For minute data on Yahoo Finance, check if we need to adjust for the 30-day limit
            if yf_timeframe in ['1m', '2m', '5m', '15m', '30m', '60m', '90m']:
                # Check if requested date range exceeds 30 days for minute data
                date_diff = (end_date - start_date).days

                # If trying to get data older than 30 days, adjust the start date
                today = datetime.now().date()
                days_from_today_to_end = (today - end_date).days

                if days_from_today_to_end > 30 or date_diff > 30:
                    logger.warning(
                        "Yahoo Finance limits 1-minute data to the last 30 days. Adjusting request for %s.",
                        symbol
                    )
                    # Determine how far back we can go (30 days from today or end_date)
                    if days_from_today_to_end > 30:
                        # If end_date is too old, we can't get any minute data
                        logger.error(
                            "End date %s is more than 30 days old. Cannot retrieve minute data for %s.",
                            end_date.strftime('%Y-%m-%d'), symbol
                        )
                        # If this is a backtest for a period entirely outside the 30-day window,
                        # we'll need to skip the older chunks and only retrieve recent data

                        # Check if end_date is within last 30 days from today
                        if days_from_today_to_end <= 30:
                            # Calculate the earliest date we can request (30 days before today)
                            earliest_possible_date = today - timedelta(days=30)
                            logger.info(
                                "Adjusting start date from %s to %s for %s (30-day Yahoo limit)",
                                start_date.strftime('%Y-%m-%d'),
                                earliest_possible_date.strftime('%Y-%m-%d'),
                                symbol
                            )
                            start_date = earliest_possible_date
                        else:
                            # Can't get any data for this period
                            logger.error(
                                "Entire date range for %s is outside Yahoo's 30-day minute data window.",
                                symbol
                            )
                            return None
                    else:
                        # We can adjust the start date to be no more than 30 days before end_date
                        start_date = end_date - timedelta(days=30)
                        logger.info(
                            "Adjusted start date to %s for %s (30-day Yahoo limit)",
                            start_date.strftime('%Y-%m-%d'), symbol
                        )

                # Now create chunks within allowed timeframe
                chunks = []
                current_date = start_date
                while current_date <= end_date:
                    # For minute data, Yahoo limits to 7 days per request
                    chunk_end = min(current_date + timedelta(days=7), end_date)
                    chunks.append((current_date, chunk_end))
                    current_date = chunk_end + timedelta(days=1)  # Move to next day after chunk

                logger.info("Fetching %s data in %d chunks due to Yahoo Finance limits", symbol, len(chunks))
                chunk_dfs = []

                for i, (chunk_start, chunk_end) in enumerate(chunks):
                    logger.info("Fetching chunk %d/%d for %s: %s to %s",
                              i+1, len(chunks), symbol,
                              chunk_start.strftime('%Y-%m-%d'),
                              chunk_end.strftime('%Y-%m-%d'))

                    # Add 1 day to end_date to make it inclusive
                    try:
                        chunk_df = yf.download(
                            symbol,
                            start=chunk_start,
                            end=chunk_end + timedelta(days=1),
                            interval=yf_timeframe,
                            auto_adjust=True,
                            threads=True
                        )

                        if not chunk_df.empty:
                            chunk_clean = self._clean_data(chunk_df, f"{symbol} YF chunk {i+1}")
                            if not chunk_clean.empty:
                                chunk_dfs.append(chunk_clean)
                                logger.info("Added %d rows from chunk %d", len(chunk_clean), i+1)
                            else:
                                logger.warning("Chunk %d data is empty after cleaning", i+1)
                        else:
                            logger.warning("No data received for chunk %d", i+1)
                    except Exception as chunk_err:
                        logger.error(
                            "Error downloading chunk %d for %s: %s",
                            i+1, symbol, chunk_err
                        )
                        # Continue with next chunk rather than failing entirely

                    # Be nice to Yahoo's servers
                    time.sleep(1)

                if not chunk_dfs:
                    logger.warning("No data received from any chunks for %s", symbol)
                    return None

                # Combine chunks
                try:
                    df = pd.concat(chunk_dfs)
                    df = df[~df.index.duplicated(keep='last')]  # Remove duplicates at chunk boundaries
                    df = df.sort_index()
                    logger.info("Successfully combined %d chunks for %s, total rows: %d",
                               len(chunk_dfs), symbol, len(df))
                    return df
                except Exception as e:
                    logger.error("Error combining chunks for %s: %s", symbol, e)
                    return None
            else:
                # For daily or longer timeframes, can request all at once
                df = yf.download(
                    symbol,
                    start=start_date,
                    end=end_date + timedelta(days=1),  # Add 1 day to make end date inclusive
                    interval=yf_timeframe,
                    auto_adjust=True,
                    threads=True
                )

                if df.empty:
                    logger.warning("Empty DataFrame returned from Yahoo Finance for %s", symbol)
                    return None

                df = self._clean_data(df, symbol)
                logger.info("Successfully downloaded %d rows for %s from Yahoo Finance", len(df), symbol)
                return df

        except Exception as e:
            logger.error("Error downloading Yahoo Finance data for %s: %s", symbol, e)
            return None

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate technical indicators on the dataframe.

        Args:
            df: DataFrame with OHLCV data

        Returns:
            DataFrame with added indicators
        """
        if df.empty:
            logger.warning("Cannot calculate indicators on empty DataFrame")
            return df

        # Make a copy to avoid modifying the original
        df = df.copy()

        try:
            # Calculate SMA indicators
            df['SMA_Short'] = df['Close'].rolling(window=self.config.SMA_SHORT).mean()
            df['SMA_Long'] = df['Close'].rolling(window=self.config.SMA_LONG).mean()

            # Calculate RSI
            delta = df['Close'].diff()
            gain = delta.where(delta > 0, 0)
            loss = -delta.where(delta < 0, 0)

            avg_gain = gain.rolling(window=self.config.RSI_PERIOD).mean()
            avg_loss = loss.rolling(window=self.config.RSI_PERIOD).mean()

            rs = avg_gain / avg_loss.replace(0, 1e-9)  # Avoid division by zero
            df['RSI'] = 100 - (100 / (1 + rs))

            # Calculate ATR
            high_low = df['High'] - df['Low']
            high_close = (df['High'] - df['Close'].shift()).abs()
            low_close = (df['Low'] - df['Close'].shift()).abs()

            ranges = pd.concat([high_low, high_close, low_close], axis=1)
            true_range = ranges.max(axis=1)
            df['ATR'] = true_range.rolling(window=self.config.ATR_PERIOD).mean()

            # Calculate VWAP if enabled
            if self.config.USE_VWAP:
                df = self.calculate_vwap(df)

            # Calculate MFI if enabled
            if self.config.USE_MFI:
                typical_price = (df['High'] + df['Low'] + df['Close']) / 3
                money_flow = typical_price * df['Volume']

                # Determine positive and negative money flow
                pos_flow = money_flow.where(typical_price > typical_price.shift(1), 0)
                neg_flow = money_flow.where(typical_price < typical_price.shift(1), 0)

                # Sum values over the MFI period
                pos_sum = pos_flow.rolling(window=self.config.MFI_PERIOD).sum()
                neg_sum = neg_flow.rolling(window=self.config.MFI_PERIOD).sum()

                # Calculate money flow ratio and MFI
                money_ratio = pos_sum / neg_sum.replace(0, 1e-9)  # Avoid division by zero
                df['MFI'] = 100 - (100 / (1 + money_ratio))

            logger.debug("Indicators calculated successfully for dataframe with %d rows", len(df))
            return df

        except Exception as e:
            logger.error("Error calculating indicators: %s", e, exc_info=True)
            return df

    def calculate_vwap(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate VWAP (Volume Weighted Average Price) on the dataframe.

        Args:
            df: DataFrame with OHLCV data

        Returns:
            DataFrame with added VWAP and VWAP bands
        """
        if df.empty:
            logger.warning("Cannot calculate VWAP on empty DataFrame")
            return df

        # Make a copy to avoid modifying the original
        df = df.copy()

        try:
            # Define the period based on configuration
            vwap_period = 20  # default

            if isinstance(self.config.VWAP_PERIOD, str):
                if self.config.VWAP_PERIOD == 'D':  # Daily
                    # For 1-minute data, a day is roughly 390 minutes (6.5 hours * 60 minutes)
                    vwap_period = 390
                elif self.config.VWAP_PERIOD == 'W':  # Weekly
                    # For 1-minute data, a week is roughly 1950 minutes (5 days * 6.5 hours * 60 minutes)
                    vwap_period = 1950
                else:
                    try:
                        vwap_period = int(self.config.VWAP_PERIOD)
                    except ValueError:
                        logger.warning("Unknown VWAP period string '%s', using default %d",
                                    self.config.VWAP_PERIOD, vwap_period)
            elif isinstance(self.config.VWAP_PERIOD, int):
                vwap_period = self.config.VWAP_PERIOD

            # Calculate typical price (TP) and multiply by volume
            df['TP'] = (df['High'] + df['Low'] + df['Close']) / 3
            df['TPV'] = df['TP'] * df['Volume']

            # Calculate cumulative values over the defined period
            df['CumTPV'] = df['TPV'].rolling(window=vwap_period).sum()
            df['CumVol'] = df['Volume'].rolling(window=vwap_period).sum()

            # Calculate VWAP
            df['VWAP'] = df['CumTPV'] / df['CumVol'].replace(0, 1e-9)  # Avoid division by zero

            # Calculate VWAP bands
            deviation = self.config.VWAP_DEVIATION_PCT / 100.0  # Convert percentage to decimal
            df['VWAP_Upper'] = df['VWAP'] * (1 + deviation)
            df['VWAP_Lower'] = df['VWAP'] * (1 - deviation)

            # Clean up intermediate columns
            df = df.drop(['TP', 'TPV', 'CumTPV', 'CumVol'], axis=1)

            logger.debug("VWAP calculated successfully for dataframe with %d rows", len(df))
            return df

        except Exception as e:
            logger.error("Error calculating VWAP: %s", e, exc_info=True)
            return df

    def get_market_data(self, symbol: str, ib_connection: Optional[IB] = None, lookback_days: int = 5) -> Optional[pd.DataFrame]:
        """Get current market data for a symbol, either from IB or from cache/files.

        Args:
            symbol: The trading symbol to get data for
            ib_connection: Optional connection to Interactive Brokers
            lookback_days: Number of days to look back for data

        Returns:
            DataFrame with OHLCV and indicator data, or None if data couldn't be retrieved
        """
        logger.info("Getting current market data for %s", symbol)

        # Calculate start and end dates for data retrieval
        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=lookback_days)

        # Try to get fresh data from IB if connected
        if ib_connection and ib_connection.isConnected():
            logger.info("Fetching current market data from IB for %s", symbol)
            try:
                # Use async handling compatible with event loops
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    # We're already in an event loop, we can't use run_until_complete
                    logger.debug("Using existing event loop for %s", symbol)
                    # We'll skip IB data since we can't correctly process it in a running loop
                    # and fall back to local files/cache
                    logger.info("Skipping IB data in running event loop for %s, using cached data", symbol)
                else:
                    # No event loop running, we can use run_until_complete
                    logger.debug("No event loop running, using run_until_complete for %s", symbol)
                    df_ib = loop.run_until_complete(self._fetch_ib_historical_data(symbol, start_date, end_date, ib_connection))

                    if df_ib is not None and not df_ib.empty:
                        logger.info("Retrieved %d rows of current data from IB for %s", len(df_ib), symbol)
                        # Calculate indicators
                        df_with_indicators = self.calculate_indicators(df_ib)

                        if df_with_indicators is not None and not df_with_indicators.empty:
                            # Update cache
                            self.update_cache(symbol, df_with_indicators)
                            return df_with_indicators
                        else:
                            logger.warning("Failed to calculate indicators for %s", symbol)
                    else:
                        logger.warning("Received empty data from IB for %s", symbol)
            except Exception as e:
                logger.error("Error fetching current data from IB for %s: %s", symbol, e)

        # Try in-memory cache
        cached_data = self.get_cached_data(symbol)
        if cached_data is not None and not cached_data.empty:
            logger.info("Using cached data for %s", symbol)
            return cached_data

        # Try loading from data files
        data_dir = 'data'
        yf_timeframe = self._get_yfinance_timeframe()
        pattern = os.path.join(data_dir, f"{symbol}_*_{yf_timeframe}.csv")
        found_files = glob.glob(pattern)

        if found_files:
            logger.info("Found %d data files for %s. Using the most recent one.", len(found_files), symbol)

            # Sort files by date to get the most recent one
            sorted_files = sorted(found_files, reverse=True)

            try:
                logger.info("Loading data from %s", sorted_files[0])
                file_df = pd.read_csv(sorted_files[0], parse_dates=True, index_col=0)

                if file_df is not None and not file_df.empty:
                    file_df = self._clean_data(file_df, symbol)

                    if file_df is not None and not file_df.empty:
                        result_df = self.calculate_indicators(file_df)
                        # Cache the data for future use
                        self.update_cache(symbol, result_df)
                        logger.info("Successfully loaded %d rows from file for %s", len(result_df), symbol)
                        return result_df
            except Exception as e:
                logger.warning("Error loading file for %s: %s", symbol, e)

        # If all else fails, try to download fresh data from Yahoo Finance
        logger.info("Attempting to download current data from Yahoo Finance for %s", symbol)
        try:
            # Add buffer days for indicator calculation
            download_start = start_date - timedelta(days=10)

            # Download data
            df = self._download_yfinance_data(symbol, download_start, end_date, self.config.TIMEFRAME)

            if df is not None and not df.empty:
                # Calculate indicators
                df_with_indicators = self.calculate_indicators(df)

                if df_with_indicators is not None and not df_with_indicators.empty:
                    # Cache the data
                    self.update_cache(symbol, df_with_indicators)
                    logger.info("Successfully downloaded %d rows from Yahoo Finance for %s",
                               len(df_with_indicators), symbol)
                    return df_with_indicators

                logger.warning("Failed to calculate indicators for Yahoo Finance data for %s", symbol)
                return None

            logger.warning("Failed to download data from Yahoo Finance for %s", symbol)
            return None
        except Exception as e:
            logger.error("Error downloading Yahoo Finance data for %s: %s", symbol, e)
            return None

    def _download_yfinance_1m_batched(self, symbol: str, start_date: date, end_date: date) -> Optional[pd.DataFrame]:
        """Download 1-minute data from Yahoo Finance in batches.
        This is a compatibility method for testing purposes.

        Args:
            symbol: Trading symbol
            start_date: Start date for data
            end_date: End date for data

        Returns:
            DataFrame with OHLCV data or None if failed
        """
        return self._download_yfinance_data(symbol, start_date, end_date, "1m")
