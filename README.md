---
title: Trading Algo Backtester
emoji: 📈
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
short_description: Backtest classic trading strategies on real historical stock data
---

# 📈 Trading Algorithm Backtester

A Hugging Face Space for backtesting classic trading algorithms on real historical market data powered by [yfinance](https://github.com/ranaroussi/yfinance) and [Gradio](https://gradio.app).

## Strategies

| Strategy | Description |
|---|---|
| **SMA Crossover** | Buys on golden cross (short SMA > long SMA), sells on death cross |
| **EMA Crossover** | Same concept using Exponential Moving Averages for faster signals |
| **RSI** | Mean-reversion — buys when RSI < oversold, sells when RSI > overbought |
| **Bollinger Bands** | Buys when price hits lower band, exits at middle band |
| **MACD** | Momentum — buys when MACD line crosses above signal line |

## Usage

1. Select a strategy from the dropdown
2. Enter a ticker symbol (e.g. `SPY`, `AAPL`, `BTC-USD`)
3. Set the date range and starting capital
4. Tune strategy-specific parameters with sliders
5. Click **🚀 Run Backtest**

Results include a full performance metrics table, an interactive chart (price with trade signals, equity curve, drawdown), and a complete trade log.

## Disclaimer

Past performance does not guarantee future results. This tool is for **educational purposes only**.
