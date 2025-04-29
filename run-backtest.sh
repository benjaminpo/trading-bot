#!/bin/sh
# This script deletes all __pycache__ directories and .pyc/.pyo files in the current directory and its subdirectories.
# It then clears the terminal and runs the main.py script using the Python interpreter from a virtual environment.
# Usage: ./run.sh
# Make sure to give execute permission to the script before running it:
# chmod +x run.sh
# Delete all __pycache__ directories and .pyc/.pyo files
# Find all __pycache__ directories and delete them
find . -type d -name "__pycache__" | xargs rm -rf
# Find all .pyc and .pyo files and delete them
find . -type f \( -name "*.pyc" -o -name "*.pyo" \) | xargs rm -f
clear
/Users/benjaminpo/day-trading-bot/.venv/bin/python /Users/benjaminpo/day-trading-bot/main.py --mode=backtest --list-trades
