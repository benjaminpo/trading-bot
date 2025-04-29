#!/usr/bin/env python
"""
Test runner for day-trading-bot unit tests.

Run this script to execute all unit tests in the project.
"""
import unittest
import sys
import os
import logging


def run_all_tests():
    """Discover and run all unit tests."""
    # Set up test environment
    # Set TEST_MODE environment variable to disable caching during tests
    os.environ['DATA_HANDLER_TEST_MODE'] = 'True'

    # Reduce logging noise during tests
    logging.basicConfig(level=logging.ERROR)

    # Ensure tests directory is in Python path
    sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

    # Discover and run all tests
    test_loader = unittest.TestLoader()
    test_suite = test_loader.discover('tests', pattern='test_*.py')

    test_runner = unittest.TextTestRunner(verbosity=2)
    result = test_runner.run(test_suite)

    # Clean up test environment
    os.environ.pop('DATA_HANDLER_TEST_MODE', None)

    # Return non-zero exit code if any tests failed
    return 0 if result.wasSuccessful() else 1


if __name__ == '__main__':
    sys.exit(run_all_tests())
