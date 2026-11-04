# QQQ paper trading agent

This Python project applies morning risk and closing buyback rules to QQQ minute bars. It keeps a paper account between scheduled runs and exports daily backtest results to Excel.

Personal research project. Built with AI assistance.

An offline paper-account example, using invented prices and $1,000 starting cash:

```text
Bought 9 shares; cash $99.10
Risk day: True
Sold 9 shares; cash $1007.19
```

## Replay the example

Requires Python 3.12. On macOS or Linux, install and run this offline example:

```sh
git clone https://github.com/yy31104/os-base-agent.git
cd os-base-agent
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python - <<'PYTHON'
from os_base_agent.paper import State, buy_max, sell_all
from os_base_agent.strategy import risk_day
state = State(cash=1000.0)
bought = buy_max(state, price=100.0, cost_bps=10.0)
print(f"Bought {bought} shares; cash ${state.cash:.2f}")
print(f"Risk day: {risk_day(0.01, -0.002, 0.006, -0.001)}")
sold = sell_all(state, price=101.0, cost_bps=10.0)
print(f"Sold {sold} shares; cash ${state.cash:.2f}")
PYTHON
```

On Windows, create the environment with `py -3.12 -m venv .venv`, activate `.venv\Scripts\Activate.ps1`, and paste the example's Python lines into `python`.

## Checks and inputs

Tests take about a second after installation:

```sh
python -m pytest -q
```

[Morning](scripts/run_morning.py) and [closing](scripts/run_close.py) jobs enforce separate New York trading windows; small JSON files carry paper-account and notification state between runs. [Strategy thresholds](os_base_agent/strategy.py) use rolling quantiles with fixed fallbacks for short histories.

The [backtest](scripts/backtest_os_base_csv.py) reads a chosen local minute CSV, while scheduled jobs fetch recent bars through yfinance. [Usage](docs/usage.md) covers the data format, configuration, and Windows launchers.

## Limits

- This is a paper-trading research project. It is not investment advice; backtests do not represent live results.
- Scheduled runs depend on external market data and local scheduling; input data and runtime state stay local.
- The [dashboard](docs/dashboard.md) shows an earlier backtest whose input dataset is excluded from the clone.
