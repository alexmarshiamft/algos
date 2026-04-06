"""
Trading Algorithm Backtester
Backtest classic trading strategies on real historical market data.
"""

import warnings
warnings.filterwarnings("ignore")

import gradio as gr
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─────────────────────────────────────────────────────────────────────────────
# Technical Indicators
# ─────────────────────────────────────────────────────────────────────────────

def _sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=window).mean()


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def _bollinger(series: pd.Series, period: int = 20, num_std: float = 2.0):
    mid = series.rolling(window=period).mean()
    std = series.rolling(window=period).std()
    return mid + num_std * std, mid, mid - num_std * std  # upper, mid, lower


def _macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9):
    macd_line = _ema(series, fast) - _ema(series, slow)
    signal_line = _ema(macd_line, signal)
    return macd_line, signal_line


# ─────────────────────────────────────────────────────────────────────────────
# Strategy Signal Generators  →  pd.Series of {0 = flat, 1 = long}
# ─────────────────────────────────────────────────────────────────────────────

def _sma_crossover(data: pd.DataFrame, p1: int, p2: int, _p3: int) -> pd.Series:
    close = data["Close"]
    fast, slow = _sma(close, p1), _sma(close, p2)
    return (fast > slow).astype(int).fillna(0)


def _ema_crossover(data: pd.DataFrame, p1: int, p2: int, _p3: int) -> pd.Series:
    close = data["Close"]
    fast, slow = _ema(close, p1), _ema(close, p2)
    return (fast > slow).astype(int).fillna(0)


def _rsi_strategy(data: pd.DataFrame, p1: int, p2: int, p3: int) -> pd.Series:
    """p1=period, p2=oversold level, p3=overbought level"""
    rsi_vals = _rsi(data["Close"], p1)
    pos = 0
    positions = []
    for r in rsi_vals:
        if np.isnan(r):
            positions.append(0)
            continue
        if pos == 0 and r < p2:
            pos = 1
        elif pos == 1 and r > p3:
            pos = 0
        positions.append(pos)
    return pd.Series(positions, index=data.index)


def _bollinger_strategy(data: pd.DataFrame, p1: int, p2: float, _p3: int) -> pd.Series:
    """p1=period, p2=std multiplier"""
    close = data["Close"]
    _upper, mid, lower = _bollinger(close, p1, p2)
    pos = 0
    positions = []
    for c, l, m in zip(close, lower, mid):
        if np.isnan(l) or np.isnan(m):
            positions.append(0)
            continue
        if pos == 0 and c < l:
            pos = 1
        elif pos == 1 and c > m:
            pos = 0
        positions.append(pos)
    return pd.Series(positions, index=data.index)


def _macd_strategy(data: pd.DataFrame, p1: int, p2: int, p3: int) -> pd.Series:
    macd_line, signal_line = _macd(data["Close"], p1, p2, p3)
    return (macd_line > signal_line).astype(int).fillna(0)


# ─────────────────────────────────────────────────────────────────────────────
# Backtesting Engine
# ─────────────────────────────────────────────────────────────────────────────

def _run_backtest(
    data: pd.DataFrame,
    signal: pd.Series,
    initial_cash: float = 10_000.0,
    commission: float = 0.001,
):
    """
    Long-only backtesting engine.

    Enters long when signal transitions 0 → 1.
    Exits when signal transitions 1 → 0.
    All trades execute at the bar's closing price.

    Returns
    -------
    stats       : dict of performance metrics
    equity_df   : DataFrame with Equity and DrawdownPct columns
    trades_df   : DataFrame of individual trades
    """
    close = data["Close"].astype(float).values
    sig = signal.values.astype(int)
    dates = data.index
    n = len(close)

    cash = initial_cash
    shares = 0.0
    equity = np.full(n, initial_cash, dtype=float)
    trades = []
    entry_price = 0.0
    entry_time = None
    in_position = False

    for i in range(n):
        price = close[i]
        prev_sig = sig[i - 1] if i > 0 else 0
        curr_sig = sig[i]

        # Enter on 0 → 1 crossover
        if not in_position and curr_sig == 1 and prev_sig == 0:
            shares = cash / (price * (1.0 + commission))
            cash -= shares * price * (1.0 + commission)
            entry_price = price
            entry_time = dates[i]
            in_position = True

        # Exit on 1 → 0 crossover
        elif in_position and curr_sig == 0 and prev_sig == 1:
            proceeds = shares * price * (1.0 - commission)
            entry_cost = shares * entry_price * (1.0 + commission)
            trades.append({
                "Entry Time": entry_time,
                "Exit Time": dates[i],
                "Entry Price ($)": round(entry_price, 4),
                "Exit Price ($)": round(price, 4),
                "Return (%)": round((price / entry_price - 1.0) * 100, 2),
                "PnL ($)": round(proceeds - entry_cost, 2),
            })
            cash += proceeds
            shares = 0.0
            in_position = False

        equity[i] = cash + shares * price

    # Close any open position at the last bar
    if in_position and shares > 0:
        price = close[-1]
        proceeds = shares * price * (1.0 - commission)
        entry_cost = shares * entry_price * (1.0 + commission)
        trades.append({
            "Entry Time": entry_time,
            "Exit Time": dates[-1],
            "Entry Price ($)": round(entry_price, 4),
            "Exit Price ($)": round(price, 4),
            "Return (%)": round((price / entry_price - 1.0) * 100, 2),
            "PnL ($)": round(proceeds - entry_cost, 2),
        })
        cash += proceeds
        equity[-1] = cash

    # Build equity DataFrame
    equity_df = pd.DataFrame({"Equity": equity}, index=dates)
    rolling_max = equity_df["Equity"].cummax()
    equity_df["DrawdownPct"] = (equity_df["Equity"] - rolling_max) / rolling_max * 100.0

    trades_df = pd.DataFrame(trades)

    # ── Performance statistics ──────────────────────────────────────────────
    final_equity = float(equity_df["Equity"].iloc[-1])
    total_return = (final_equity / initial_cash - 1.0) * 100.0
    bh_return = (float(close[-1]) / float(close[0]) - 1.0) * 100.0
    max_dd = float(equity_df["DrawdownPct"].min())

    days = max((dates[-1] - dates[0]).days, 1)
    ann_return = ((final_equity / initial_cash) ** (365.0 / days) - 1.0) * 100.0

    daily_rets = equity_df["Equity"].pct_change().dropna()
    std = float(daily_rets.std())
    sharpe = float(daily_rets.mean() / std * np.sqrt(252)) if std > 0 else 0.0
    neg_std = float(daily_rets[daily_rets < 0].std())
    sortino = float(daily_rets.mean() / neg_std * np.sqrt(252)) if neg_std > 0 else 0.0

    n_trades = len(trades_df)

    stats = {
        "Start": str(dates[0].date()),
        "End": str(dates[-1].date()),
        "Return [%]": round(total_return, 2),
        "Buy & Hold Return [%]": round(bh_return, 2),
        "Return (Ann.) [%]": round(ann_return, 2),
        "Sharpe Ratio": round(sharpe, 3),
        "Sortino Ratio": round(sortino, 3),
        "Max. Drawdown [%]": round(max_dd, 2),
        "Final Equity [$]": round(final_equity, 2),
        "# Trades": n_trades,
    }

    if n_trades > 0:
        winners = trades_df[trades_df["PnL ($)"] > 0]
        stats["Win Rate [%]"] = round(len(winners) / n_trades * 100.0, 1)
        stats["Best Trade [%]"] = round(float(trades_df["Return (%)"].max()), 2)
        stats["Worst Trade [%]"] = round(float(trades_df["Return (%)"].min()), 2)
        stats["Avg. Trade [%]"] = round(float(trades_df["Return (%)"].mean()), 2)
        gross_profit = float(winners["PnL ($)"].sum())
        gross_loss = abs(float(trades_df[trades_df["PnL ($)"] < 0]["PnL ($)"].sum()))
        stats["Profit Factor"] = (
            round(gross_profit / gross_loss, 3) if gross_loss > 0 else float("inf")
        )

    return stats, equity_df, trades_df


# ─────────────────────────────────────────────────────────────────────────────
# Chart Builder
# ─────────────────────────────────────────────────────────────────────────────

def _build_chart(
    data: pd.DataFrame,
    equity_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    title: str,
) -> go.Figure:
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.5, 0.3, 0.2],
        subplot_titles=("Price & Trade Signals", "Portfolio Equity", "Drawdown (%)"),
        vertical_spacing=0.06,
    )

    # Row 1 — Candlestick
    fig.add_trace(
        go.Candlestick(
            x=data.index,
            open=data["Open"],
            high=data["High"],
            low=data["Low"],
            close=data["Close"],
            name="Price",
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
            showlegend=False,
        ),
        row=1, col=1,
    )

    # Buy / Sell markers
    if not trades_df.empty:
        fig.add_trace(
            go.Scatter(
                x=trades_df["Entry Time"],
                y=trades_df["Entry Price ($)"],
                mode="markers",
                name="Buy",
                marker=dict(
                    symbol="triangle-up", size=12, color="#26a69a",
                    line=dict(width=1, color="white"),
                ),
            ),
            row=1, col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=trades_df["Exit Time"],
                y=trades_df["Exit Price ($)"],
                mode="markers",
                name="Sell",
                marker=dict(
                    symbol="triangle-down", size=12, color="#ef5350",
                    line=dict(width=1, color="white"),
                ),
            ),
            row=1, col=1,
        )

    # Row 2 — Equity curve
    fig.add_trace(
        go.Scatter(
            x=equity_df.index,
            y=equity_df["Equity"],
            name="Equity",
            line=dict(color="#2196F3", width=2),
            fill="tozeroy",
            fillcolor="rgba(33,150,243,0.1)",
        ),
        row=2, col=1,
    )

    # Row 3 — Drawdown
    fig.add_trace(
        go.Scatter(
            x=equity_df.index,
            y=equity_df["DrawdownPct"],
            name="Drawdown",
            line=dict(color="#FF5722", width=1),
            fill="tozeroy",
            fillcolor="rgba(255,87,34,0.3)",
        ),
        row=3, col=1,
    )

    fig.update_layout(
        title=f"<b>{title}</b>",
        height=720,
        template="plotly_dark",
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=60, r=30, t=80, b=40),
    )
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Value ($)", row=2, col=1)
    fig.update_yaxes(title_text="DD (%)", row=3, col=1)

    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Strategy Registry
# ─────────────────────────────────────────────────────────────────────────────

STRATEGIES = {
    "SMA Crossover": {
        "fn": _sma_crossover,
        "description": (
            "**SMA Crossover** — Buys when the short Simple Moving Average crosses "
            "above the long SMA (golden cross) and sells on the reverse (death cross). "
            "Classic trend-following strategy."
        ),
        "p1": dict(label="Short SMA Period",   default=20,  min=2,   max=200, step=1),
        "p2": dict(label="Long SMA Period",     default=50,  min=5,   max=500, step=1),
        "p3": dict(label="—", default=9, min=2, max=100, step=1, visible=False),
    },
    "EMA Crossover": {
        "fn": _ema_crossover,
        "description": (
            "**EMA Crossover** — Same concept as SMA Crossover but uses Exponential "
            "Moving Averages, which react faster to recent price changes, generating "
            "earlier entry and exit signals."
        ),
        "p1": dict(label="Short EMA Period",   default=12,  min=2,   max=100, step=1),
        "p2": dict(label="Long EMA Period",     default=26,  min=5,   max=200, step=1),
        "p3": dict(label="—", default=9, min=2, max=100, step=1, visible=False),
    },
    "RSI": {
        "fn": _rsi_strategy,
        "description": (
            "**RSI (Relative Strength Index)** — Mean-reversion strategy. "
            "Buys when RSI drops below the oversold threshold and holds until "
            "RSI rises above the overbought threshold."
        ),
        "p1": dict(label="RSI Period",         default=14,  min=2,   max=50,  step=1),
        "p2": dict(label="Oversold Level",      default=30,  min=5,   max=49,  step=1),
        "p3": dict(label="Overbought Level",    default=70,  min=51,  max=95,  step=1, visible=True),
    },
    "Bollinger Bands": {
        "fn": _bollinger_strategy,
        "description": (
            "**Bollinger Bands** — Buys when price touches the lower band (statistically "
            "oversold) and exits when price returns to the middle band (the rolling mean)."
        ),
        "p1": dict(label="BB Period",           default=20,  min=5,   max=100, step=1),
        "p2": dict(label="Std Dev Multiplier",  default=2.0, min=0.5, max=5.0, step=0.1),
        "p3": dict(label="—", default=9, min=2, max=100, step=1, visible=False),
    },
    "MACD": {
        "fn": _macd_strategy,
        "description": (
            "**MACD (Moving Average Convergence Divergence)** — Momentum strategy. "
            "Buys when the MACD line crosses above the signal line and sells on the "
            "reverse crossover."
        ),
        "p1": dict(label="Fast EMA Period",    default=12,  min=2,   max=50,  step=1),
        "p2": dict(label="Slow EMA Period",     default=26,  min=5,   max=100, step=1),
        "p3": dict(label="Signal Period",       default=9,   min=2,   max=50,  step=1, visible=True),
    },
}

STRATEGY_NAMES = list(STRATEGIES.keys())


# ─────────────────────────────────────────────────────────────────────────────
# Main Backtest Runner (called by Gradio)
# ─────────────────────────────────────────────────────────────────────────────

def run_backtest(
    strategy_name: str,
    ticker: str,
    start_date: str,
    end_date: str,
    initial_cash: float,
    commission: float,
    p1,
    p2,
    p3,
):
    try:
        ticker = ticker.strip().upper()

        # Download OHLCV data
        data = yf.download(
            ticker,
            start=start_date,
            end=end_date,
            auto_adjust=True,
            progress=False,
        )

        if data.empty:
            err = pd.DataFrame({"Error": [f"No data found for ticker '{ticker}'."]})
            return err, None, None

        # Flatten MultiIndex columns produced by some yfinance versions
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        # Remove timezone information (present for crypto tickers)
        if hasattr(data.index, "tz") and data.index.tz is not None:
            data.index = data.index.tz_convert(None)

        # Keep only OHLCV
        data = data[["Open", "High", "Low", "Close", "Volume"]].dropna()

        if len(data) < 60:
            err = pd.DataFrame(
                {"Error": ["Not enough data. Use a longer date range or different ticker."]}
            )
            return err, None, None

        # Generate signals
        strategy = STRATEGIES[strategy_name]
        signal = strategy["fn"](data, p1, p2, p3)

        # Run backtest engine
        stats, equity_df, trades_df = _run_backtest(
            data, signal, float(initial_cash), float(commission)
        )

        metrics_df = pd.DataFrame(
            [{"Metric": k, "Value": str(v)} for k, v in stats.items()]
        )
        chart_title = f"{strategy_name}  ·  {ticker}  ·  {start_date} → {end_date}"
        fig = _build_chart(data, equity_df, trades_df, chart_title)

        trades_out = trades_df if not trades_df.empty else None
        return metrics_df, fig, trades_out

    except Exception as exc:
        import traceback
        msg = f"{type(exc).__name__}: {exc}\n\n{traceback.format_exc()}"
        return pd.DataFrame({"Error": [msg]}), None, None


# ─────────────────────────────────────────────────────────────────────────────
# Gradio UI Callback: update sliders when strategy changes
# ─────────────────────────────────────────────────────────────────────────────

def _update_strategy_ui(strategy_name: str):
    s = STRATEGIES[strategy_name]
    p1, p2, p3 = s["p1"], s["p2"], s["p3"]
    return (
        gr.update(value=s["description"]),
        gr.update(
            label=p1["label"], value=p1["default"],
            minimum=p1["min"], maximum=p1["max"], step=p1["step"],
        ),
        gr.update(
            label=p2["label"], value=p2["default"],
            minimum=p2["min"], maximum=p2["max"], step=p2["step"],
        ),
        gr.update(
            label=p3["label"], value=p3["default"],
            minimum=p3["min"], maximum=p3["max"], step=p3["step"],
            visible=p3.get("visible", False),
        ),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Build Gradio Interface
# ─────────────────────────────────────────────────────────────────────────────

_default_name = STRATEGY_NAMES[0]
_ds = STRATEGIES[_default_name]

with gr.Blocks(
    title="📈 Trading Algorithm Backtester",
    theme=gr.themes.Soft(primary_hue="blue"),
    css=".gradio-container { max-width: 1200px !important; margin: auto; }",
) as demo:

    gr.Markdown(
        """
        # 📈 Trading Algorithm Backtester
        Test classic trading strategies against **real historical market data**.
        Choose a strategy, set parameters, pick a ticker and date range, then click **Run Backtest**.
        """
    )

    # ── Configuration row ─────────────────────────────────────────────────
    with gr.Row():
        with gr.Column(scale=3):
            strategy_dd = gr.Dropdown(
                choices=STRATEGY_NAMES,
                value=_default_name,
                label="Strategy",
            )
            strategy_desc = gr.Markdown(_ds["description"])

        with gr.Column(scale=2):
            ticker_input = gr.Textbox(
                value="SPY",
                label="Ticker Symbol",
                placeholder="SPY · AAPL · TSLA · BTC-USD · GLD …",
            )
            with gr.Row():
                start_date = gr.Textbox(value="2018-01-01", label="Start Date (YYYY-MM-DD)")
                end_date   = gr.Textbox(value="2024-01-01", label="End Date (YYYY-MM-DD)")

        with gr.Column(scale=2):
            cash_input   = gr.Number(value=10_000, label="Starting Capital ($)", minimum=100)
            commission_n = gr.Number(
                value=0.001, label="Commission Rate (e.g. 0.001 = 0.1%)",
                minimum=0.0, maximum=0.05, step=0.0001,
            )

    # ── Strategy parameter sliders ────────────────────────────────────────
    with gr.Row():
        p1_slider = gr.Slider(
            minimum=_ds["p1"]["min"], maximum=_ds["p1"]["max"],
            value=_ds["p1"]["default"], step=_ds["p1"]["step"],
            label=_ds["p1"]["label"],
        )
        p2_slider = gr.Slider(
            minimum=_ds["p2"]["min"], maximum=_ds["p2"]["max"],
            value=_ds["p2"]["default"], step=_ds["p2"]["step"],
            label=_ds["p2"]["label"],
        )
        p3_slider = gr.Slider(
            minimum=_ds["p3"]["min"], maximum=_ds["p3"]["max"],
            value=_ds["p3"]["default"], step=_ds["p3"]["step"],
            label=_ds["p3"]["label"],
            visible=_ds["p3"].get("visible", False),
        )

    run_btn = gr.Button("🚀 Run Backtest", variant="primary", size="lg")

    # ── Output widgets ────────────────────────────────────────────────────
    with gr.Row():
        metrics_out = gr.Dataframe(
            headers=["Metric", "Value"],
            label="Performance Metrics",
            wrap=True,
            interactive=False,
        )

    chart_out = gr.Plot(label="Chart")

    trades_out = gr.Dataframe(
        headers=["Entry Time", "Exit Time", "Entry Price ($)", "Exit Price ($)", "Return (%)", "PnL ($)"],
        label="Trade Log",
        wrap=True,
        interactive=False,
    )

    # ── Example presets ───────────────────────────────────────────────────
    gr.Examples(
        examples=[
            ["SMA Crossover",   "SPY",     "2018-01-01", "2024-01-01", 10000, 0.001, 20,   50,  9],
            ["EMA Crossover",   "AAPL",    "2019-01-01", "2024-01-01", 10000, 0.001, 12,   26,  9],
            ["RSI",             "QQQ",     "2018-01-01", "2024-01-01", 10000, 0.001, 14,   30, 70],
            ["Bollinger Bands", "MSFT",    "2018-01-01", "2024-01-01", 10000, 0.001, 20,  2.0,  9],
            ["MACD",            "BTC-USD", "2019-01-01", "2024-01-01", 10000, 0.001, 12,   26,  9],
        ],
        inputs=[
            strategy_dd, ticker_input, start_date, end_date,
            cash_input, commission_n, p1_slider, p2_slider, p3_slider,
        ],
        label="📋 Example Presets",
    )

    gr.Markdown(
        """
        ---
        **Available Strategies:**

        | Strategy | Signal Logic |
        |---|---|
        | SMA Crossover | Enter when short SMA > long SMA; exit on reversal |
        | EMA Crossover | Enter when short EMA > long EMA; exit on reversal |
        | RSI | Enter when RSI < oversold; exit when RSI > overbought |
        | Bollinger Bands | Enter when close < lower band; exit when close > middle band |
        | MACD | Enter when MACD line > signal line; exit on reversal |

        > ⚠️ **Disclaimer**: Past performance does not guarantee future results.
        > This tool is for **educational purposes only** and does not constitute financial advice.
        """
    )

    # ── Event handlers ────────────────────────────────────────────────────
    strategy_dd.change(
        fn=_update_strategy_ui,
        inputs=[strategy_dd],
        outputs=[strategy_desc, p1_slider, p2_slider, p3_slider],
    )

    run_btn.click(
        fn=run_backtest,
        inputs=[
            strategy_dd, ticker_input, start_date, end_date,
            cash_input, commission_n, p1_slider, p2_slider, p3_slider,
        ],
        outputs=[metrics_out, chart_out, trades_out],
    )

if __name__ == "__main__":
    demo.launch()
