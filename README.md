# QQQ paper trading agent

![Python](https://img.shields.io/badge/Python-3.12-2c7a7b?style=flat-square&labelColor=202830)
![Data](https://img.shields.io/badge/Data-pandas-2c7a7b?style=flat-square&labelColor=202830)

A late scheduled run can change a daily strategy even when its signal is unchanged.

This project takes QQQ minute bars and historical opening returns, then applies a morning risk rule and a closing buyback rule. It keeps a paper account between runs and exports daily backtest results to Excel. Separate morning and close jobs handle New York trading times, saved state, and optional Telegram updates.

Personal research project. Built with AI assistance.

[Run locally](#run-locally) · [Usage](docs/usage.md) · [Dashboard](docs/dashboard.md)

An offline paper-account example, using invented prices and $1,000 starting cash:

```text
Bought 9 shares; cash $99.10
Risk day: True
Sold 9 shares; cash $1007.19
```

## How it works

1. [`history.py`](os_base_agent/history.py) stores daily opening gaps and early returns.
2. [`strategy.py`](os_base_agent/strategy.py) calculates rolling quantiles and applies buffered risk thresholds.
3. [`run_morning.py`](scripts/run_morning.py) checks the trading day and time window, refreshes inputs, and records paper-account decisions.
4. [`run_close.py`](scripts/run_close.py) evaluates the close, applies the buyback rule, and saves state for the next run.
5. [`backtest_os_base_csv.py`](scripts/backtest_os_base_csv.py) replays a local minute CSV and writes summary and daily-log sheets.

Short histories use fixed fallback thresholds. Both execution jobs share the paper-account operations in [`paper.py`](os_base_agent/paper.py).

## Project layout

| Path | What | Start here |
| --- | --- | --- |
| `os_base_agent/` | Strategy rules, paper account, data and runtime helpers | [strategy.py](os_base_agent/strategy.py) |
| `scripts/` | Backtests, scheduled jobs and Windows launchers | [run_morning.py](scripts/run_morning.py) |
| `tests/` | Paper-account math, thresholds and config validation | [test_strategy.py](tests/test_strategy.py) |
| `docs/` | Data format, scheduling and earlier dashboard screenshots | [usage.md](docs/usage.md) |

## Run locally

From the repository root, with Python 3.12:

```sh
python3.12 -m venv .venv
```

```sh
source .venv/bin/activate
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1`.

```sh
python -m pip install -r requirements.txt
```

Run the example above:

```sh
python - <<'PY'
from os_base_agent.paper import State, buy_max, sell_all
from os_base_agent.strategy import risk_day
state = State(cash=1000.0)
bought = buy_max(state, price=100.0, cost_bps=10.0)
print(f"Bought {bought} shares; cash ${state.cash:.2f}")
print(f"Risk day: {risk_day(0.01, -0.002, 0.006, -0.001)}")
sold = sell_all(state, price=101.0, cost_bps=10.0)
print(f"Sold {sold} shares; cash ${state.cash:.2f}")
PY
```

Run the tests; they take about a second after dependencies are installed:

```sh
python -m pytest -q
```

For Windows, paste the example's Python lines into `python`, or follow the [scheduled jobs and backtest commands](docs/usage.md).

## Design notes

Morning and closing decisions run in separate jobs so each can enforce its own time window. Small JSON files carry paper-account and notification state between processes.

The backtest reads local CSV data, while the scheduled jobs fetch recent bars through yfinance. Keeping these entry points separate makes it possible to inspect the strategy offline with a chosen input file.

## Limits

- This is a paper-trading research project. It is not investment advice; backtests do not represent live results.
- Scheduled jobs depend on external market data and local scheduling. Input data and runtime state stay local.
- The dashboard shows an earlier local backtest whose input dataset is excluded; its returns cannot be reproduced from this clone alone.

## Docs

- [Data format, backtests and scheduled jobs](docs/usage.md)
- [Power BI dashboard context](docs/dashboard.md)
