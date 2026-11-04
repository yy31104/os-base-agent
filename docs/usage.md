# Data and scheduled jobs

Run commands from the repository root with the virtual environment active. Use module invocation so Python can import the local package.

## Local minute data

The backtest and history initializer read CSV columns `Time(EST)`, `Open`, `High`, `Low`, `Close`, and `Volume`. Timestamps use `YYYY/MM/DD HH:MM` as New York local wall-clock time (EST or EDT); the CSV carries no UTC offset, and the offline parsers do no timezone conversion. Each usable trading day needs bars at 09:30, 09:35 and 09:40, plus a closing bar; use 15:59 for a full session. The first day supplies the previous close for the next day's features.

Place your input at `data/QQQ_minutes.csv`. Data, outputs, state and configuration are ignored by Git.

Initialize the daily history store:

```sh
python -m scripts.init_history_from_csv --csv data/QQQ_minutes.csv --out data/history_store.csv
```

Run a local backtest:

```sh
python -m scripts.backtest_os_base_csv --csv data/QQQ_minutes.csv
```

The default output is `outputs/os_base_backtest_report.xlsx`, with `summary` and `daily_log` sheets. Use `--out` to choose another path. The report includes the strategy and a buy-and-hold baseline with the same initial cash and transaction-cost setting; inspect the daily log alongside the summary.

## Scheduled paper jobs

Create a local config using a command that works on both Windows and POSIX shells:

```sh
python -c "from shutil import copyfile; copyfile('config.example.json', 'config.json')"
```

The example uses paper mode and disables Telegram. Set `history_path` to your daily history store. Keep credentials in the ignored `config.json` if you enable notifications.

The morning job refreshes an existing minute CSV and historical features before evaluating its signal. The close job reads recent bars and the saved account state. Both use New York market time; schedule them around the opening and closing windows and leave the late-run guard enabled.

```sh
python -m scripts.run_morning --config config.json
```

```sh
python -m scripts.run_close --config config.json
```

The default minute input is now `data/QQQ_minutes.csv`. Pass `--minute-csv` to the morning job or `--csv` to the updater to keep an existing local filename.

To append recent data to an existing minute file:

```sh
python -m scripts.update_qqq_history --csv data/QQQ_minutes.csv --symbol QQQ --period 8d --backup
```

On Windows, Task Scheduler can launch `scripts/run_morning.bat`, `scripts/run_close.bat`, or `scripts/update_qqq_history.bat`. Each launcher changes to the repository root before resolving `.venv` and configuration paths. Keep an existing task's launch time; update its script path after moving the checkout to this version.

`scripts/run_live_agent.py` remains available as the earlier combined entry point. The split jobs above are the documented workflow.
