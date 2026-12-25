# trading-algo

This is the code I use to research trading ideas and to trade US stocks and options through Interactive Brokers. There is also a backtester for crypto futures.

A backtest shows how an idea would have done in the past. It is easy to fool yourself with one, because if you try enough ideas, some will look good by luck. So the part I care about most is the check that comes after the backtest.

## The check

Here are 50 strategies with no skill at all. Their daily returns are random numbers, and this keeps the best one:

```python
import numpy as np
from trading_algo.quant_core.validation.report_card import build_report_card

grid = np.random.default_rng(0).normal(0, 0.01, (1260, 50))  # five years, 50 strategies
best = grid[:, (grid.mean(axis=0) / grid.std(axis=0)).argmax()]

card = build_report_card(strategy_name="best_of_50_random", returns=best, n_trials=50,
                         trial_grid=grid, cost_adjusted_returns=best - 0.0001)
print(round(card.point_sharpe, 2), card.status)
```

```
1.07 BLOCKED
```

The number is its Sharpe ratio, which is the return divided by how much it swings. On its own, 1.07 would look like a decent strategy. The check is told that 50 were tried, and blocks it. Over 200 different seeds the best one averages 1.00, and the check blocks it every time.

A strategy has to pass every one of these:

| Check | It has to be | What it catches |
|---|---|---|
| Deflated Sharpe ratio | above 0.95 | The best of many tries, like the one above |
| Low end of the 95% range for the Sharpe ratio | above 0.3 | A result that could easily be close to zero |
| Probability of backtest overfitting (PBO) | below 0.5 | Settings that win on one part of the data and lose on the rest |
| 12-month windows with a positive Sharpe ratio | at least 75% | One good year carrying all the others |
| Minimum track record length | no longer than the data | Too little history to tell |
| Sharpe ratio after higher trading costs | above 0.3 | Profits that fees and slippage would eat |

There are 22 reports in [`validation_reports/`](validation_reports): 18 blocked and 4 passed. That sounds stricter than it is, so here is what is in them. One blocked result is saved under two names. In two others the strategy never made a trade, because the $10,000 test account can't buy 100 shares of SPY or QQQ. One of the passes is a fake that I gave a hint of future returns, to make sure the check can also say yes. That leaves 18 real tests, 15 blocked and 3 passed.

The three that passed all sell options on the S&P 500. They earn a little most months and can lose a lot in a crash, so passing doesn't make them safe. Their option prices were also worked out with a formula from the VIX, an index of how much the market is expected to move. Real quotes could give a different result.

## How the strategies are doing

Five of the stock strategies together made 71% in a backtest from 2016 to February 2026. Holding SPY, a fund that follows the S&P 500, made 237%.

This page used to say 151%. That was too high, because the backtester had two mistakes. It saw a little of the next day's prices, and it got slippage backwards when it sold part of a position. Without the first mistake the result is 80%, and without both it is 71%. Even that is too good, because seven of the eleven stocks and funds were picked knowing how they had done.

Split into 14 test windows, the average Sharpe ratio was -0.63, and only three of the windows were above zero ([full report](backtest_results/10yr_validated_report.txt)). The report calls this "ROBUST" and "SIGNIFICANT", but both labels are wrong. [Known issues](#known-issues) says why.

The nine crypto strategies together had a Sharpe ratio of 0.28 in my last run, from March 2026. Holding Bitcoin had 0.80. Only three of the nine made money on their own. The output of that run isn't in the repo. Don't rely on these numbers, because the crypto backtester still has mistakes ([Known issues](#known-issues)).

Neither group has a report from the check yet.

## What's inside

| Piece | Where | What it does |
|---|---|---|
| The check | `trading_algo/quant_core/validation/` | The six tests above |
| Stock strategies | `trading_algo/multi_strategy/` | 15 strategies behind one controller, such as momentum, reversal, pairs and opening range |
| Options strategies | `trading_algo/quant_core/strategies/options/` | Ways to earn from selling options: the wheel, PMCC, jade lizard, put spreads and others |
| Crypto strategies | `crypto_alpha/` | 9 strategies on perpetual futures and their own backtester. Prices come from Binance. It can't place orders |
| Point-in-time data | `trading_algo/data/` | Works out which stocks were in an index on a given day, and what prices looked like before later splits, so a backtest can't see the future. You have to load the index history yourself |
| NautilusTrader backtests | `scripts/nautilus_backtest.py` | Runs three of the stock strategies on a second, independent engine. Needs `requirements-nautilus.txt` |
| Broker command line | `trading_algo/ibkr_tool.py` | 48 commands for quotes, option chains, history, scanners, orders and margin previews |
| Account reports | `trading_algo/flex_tool.py` | 30 commands for statements, profit and loss, cash and dividends |
| ATLAS | `trading_algo/quant_core/models/atlas/` | A deep-learning trader. The check blocked it |
| Gemini trader | `trading_algo/llm/` | A chat and a trading loop. I stopped letting it pick trades, because [the research doesn't support it](docs/TRADITIONAL_VS_AI_TRADING_VERDICT.md) |
| RAT | `trading_algo/rat/` | Experiments |

## The backtester

The whole system is worthless if the backtests lie, so it got a lot of attention.

- A signal on one bar is filled at the next bar's open, not at the price that produced it.
- Trades pay $0.0035 a share in commission and 0.02% in slippage.
- The ten-year test is also cut into 14 back-to-back windows, so one lucky stretch can't hide the rest.
- The crypto backtester also charges funding at the hours the exchanges do, and closes a position that runs out of margin.

It gets tested too. [`fraud_detection.py`](crypto_alpha/scripts/fraud_detection.py) replaces the crypto signals with coin flips, which should make nothing, and doubles the costs, which should hurt. If the coin flips make money or the extra costs don't hurt, the backtester is lying. It also reverses every trade, which should lose money if the strategies are any good.

Three of the stock strategies can also be run on NautilusTrader, a separate engine. On a single stock, with slippage turned off, the two agree trade for trade, leaving out trades of less than one share. For Apple from 2016 to 2026 that was 1,263 trades ([changelog](CHANGELOG.md)). Runs with several stocks haven't been compared yet.

## Install

You need Python 3.11 or newer.

```bash
git clone https://github.com/mahimn01/trading-algo
cd trading-algo
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run it

These need no broker account:

| Command | What it does |
|---|---|
| `python scripts/validate_wheel.py --symbol AAPL` | Puts one options strategy through the check, in a few seconds |
| `python scripts/run_10yr_backtest.py` | Backtests five of the stock strategies from 2016 to 2026. Takes about 23 minutes with eight processes. The saved run took 39 with one |
| `python crypto_alpha/scripts/deep_analysis.py` | Backtests the crypto strategies, after downloading prices from Binance |
| `python crypto_alpha/scripts/fraud_detection.py` | Runs the coin-flip tests |

These need Interactive Brokers' TWS or IB Gateway running:

| Command | What it does |
|---|---|
| `python -m trading_algo --paper paper-smoke` | Checks the connection to a paper account, which trades with pretend money (IB Gateway, port 4002) |
| `python run.py --dry-run` | Watches the market and prints the trades it would make (TWS, port 7497) |
| `python scripts/validate_edge.py --symbols NQ ES` | Tests opening range, gap and VWAP patterns on futures |

Without `--dry-run`, and with `TRADING_LIVE_ENABLED=true`, `run.py` places orders on the paper account. It refuses to trade on a live one.

## Trading with real money

There are two command lines, and they behave differently.

`python -m trading_algo` refuses any account that isn't a paper account, unless you add `--live` or set `TRADING_ALLOW_LIVE=true`. It sends no orders to Interactive Brokers until `TRADING_LIVE_ENABLED=true` is set too. On a live account you then have to type `YES` for every order, change and cancellation.

`python -m trading_algo.ibkr_tool` connects to port 4001 unless you tell it otherwise, and that is the live account. It is mostly for reading. To place an order you have to add `--yes`.

Two more things apply to both:

- `python -m trading_algo halt --reason "..."` stops new and changed orders until you resume, including those of a strategy that is already running. You can still cancel orders.
- With `TRADING_CONSTITUTION_REQUIRED=true`, an order is refused unless it has just passed `constitution-check`, a list of 16 written rules. You run that check before a single order, and the trading loops run it themselves. Eleven of the rules can block an order and five only warn. One that blocks is that no more than half the account goes into a single theme, such as metals. This is off by default.

They apply to `run.py` as well. [docs/SAFETY.md](docs/SAFETY.md) has everything that is checked before an order goes out.

I keep IB Gateway running with IBC, which restarts it at 23:55 every night so that it survives Interactive Brokers' nightly disconnect.

## Known issues

- `wheel-live` assumes that every order it sends gets filled. If a sale is refused or never fills, it later buys back an option it never sold. If a buy-back never fills, it sells the next option on top of the old one. Compare your positions at Interactive Brokers after every trade.
- `run.py --multi-strategy` sends the full order again each time a strategy repeats its signal, and it never closes a position. Use it only with `--dry-run`.
- Position limits per strategy don't do anything, because the controller never fills in `_strategy_positions`. Filling it in isn't enough. Most of the strategies never say when they are done with a stock, so in a test with a limit of three the strategy stayed stuck in its first three stocks.
- Some labels in the ten-year report are wrong. "ACCEPTABLE" and "ROBUST" come from dividing by Sharpe ratios that are negative or close to zero. "SIGNIFICANT" mixes a yearly Sharpe ratio with daily data, and random returns with no skill got that label about 45% of the time. The t-test right below it says the result could be luck. The title also says eight strategies, but it runs five.
- In the 14 windows of the ten-year test, the prices of TLT, a bond fund, start and end about a month later than the others, because the script cuts by position in the file and TLT's file starts later. So every window but the last ends with a month in which only TLT's price moves. With the dates lined up, the average Sharpe ratio is -0.73 instead of -0.63, and the same three windows are above zero. The report's tables for single periods have this problem too. The ten-year total doesn't.
- Three older reports in `backtest_results/` haven't been run again since the stock backtester was fixed. It made all of `validated_backtest_results.txt`, and the last part of `full_backtest_2026-02-18.txt` and `volatile_backtest_2026-02-19.txt`.
- The crypto backtester has the same two mistakes that are now fixed in the stock one. It also counts the money in an open position as gone, and loses part of the profit when a position is cut or turned round. The coin-flip test can't notice that the backtester sees too much, because a coin flip knows nothing about prices.
- `backtest_v2`, the newer engine, still fills at the same bar's close unless you set `execution_policy='next_bar_open'`. Without that, results come out too good.
- ATLAS training and two of the tests need the R3000 dataset, which isn't in the repo.
- Crypto funding data has gaps, depending on the exchange it comes from.
- Trailing stops are off. They lowered the Sharpe ratio in every setup I tested, but that was before the stock backtester was fixed.

## Docs

- [How it fits together](docs/ARCHITECTURE.md)
- [Day-to-day workflows](docs/WORKFLOWS.md)
- [The SQLite audit trail](docs/DB_SCHEMA.md)
- [The Gemini trader](docs/LLM_TRADER.md)
- [How research papers used LLMs to find trading signals](docs/HOW_LLMS_WERE_USED_IN_RESEARCH.md)
- [Changelog](CHANGELOG.md)

This is my own research, not investment advice.
